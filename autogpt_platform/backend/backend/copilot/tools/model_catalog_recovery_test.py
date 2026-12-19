"""Exercise discovery through settlement via the native model tools."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from backend.blocks.fal._auth import TEST_CREDENTIALS
from backend.copilot import model_billing
from backend.copilot.model_catalog import handoff, jobs, reservations, settlement
from backend.data.credit import (
    CreditTransaction,
    CreditTransactionType,
    model_refund_committed,
    model_refund_key,
)
from backend.integrations.credentials_store import (
    replicate_credentials,
)
from backend.util.request import ResponseTooLargeError

from ._model_catalog_fixtures import INPUT_SCHEMA, MODEL, OUTPUT_SCHEMA, PREPARE
from ._model_catalog_fixtures import catalog_service as catalog_service

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def test_lost_claim_ack_does_not_fake_a_charge_or_block_retry(
    service, monkeypatch
):
    from redis.exceptions import TimeoutError as RedisTimeoutError

    token = (await service.run(**PREPARE))["request_id"]
    write = service.store.eval

    async def lose_claim(script, count, *args, **kwargs):
        result = await write(script, count, *args, **kwargs)
        if args[:2] == (reservations.RESERVATIONS, jobs.ACCEPTED):
            raise RedisTimeoutError("claim ack lost")
        return result

    with monkeypatch.context() as failure:
        failure.setattr(service.store, "eval", lose_claim)
        assert "error" in await service.run(action="run", request_id=token)
    assert not service.submissions and service.wallet.paid == 0
    assert "credits_reserved" not in await service.run(
        action="status", request_id=token
    )
    assert (await service.run(action="run", request_id=token))["status"] == "pending"
    assert service.wallet.paid == 21 and len(service.submissions) == 1


@pytest.mark.parametrize("delete_fails", [True, False])
async def test_rejected_dispatch_is_cleared_even_if_restore_fails(
    service, monkeypatch, delete_fails
):
    from redis.exceptions import ConnectionError as RedisConnectionError

    token = (await service.run(**PREPARE))["request_id"]
    respond = service.respond

    def reject(request):
        if request.url.path == "/" + MODEL:
            outage.setattr(
                reservations,
                "transfer_hash_item",
                AsyncMock(side_effect=RedisConnectionError),
            )
            if delete_fails:
                outage.setattr(
                    reservations,
                    "hash_delete_field_if_matches",
                    AsyncMock(side_effect=RedisConnectionError),
                )
            return httpx.Response(400, json={})
        return respond(request)

    with monkeypatch.context() as outage:
        outage.setattr(service, "respond", reject)
        assert "error" in await service.run(action="run", request_id=token)
    assert service.wallet.debits == [21, -21]
    if delete_fails:
        (staged,) = await service.store.hvals(jobs.ACCEPTED)
        receipt = settlement.Receipt.from_dispatch(staged)
        lookup = AsyncMock(return_value=None)
        monkeypatch.setattr(
            CreditTransaction, "prisma", lambda: SimpleNamespace(find_first=lookup)
        )
        monkeypatch.setattr(
            service.wallet,
            "model_refund_committed",
            model_refund_committed,
            raising=False,
        )
        monkeypatch.setattr(settlement, "REFUND_RECHECK_SECONDS", 0)
        await service.reconcile()
        lookup.assert_awaited_once_with(
            where={
                "userId": "user",
                "transactionKey": model_refund_key(
                    "user", service.session.session_id, receipt.node_exec_id
                ),
                "amount": 21,
                "type": CreditTransactionType.USAGE,
                "isActive": True,
            }
        )
        assert await service.store.hlen(jobs.ACCEPTED) == 1
        lookup.return_value = object()
        await service.reconcile()
        await service.reconcile()
        assert service.wallet.debits == [21, -21]
    assert not await service.store.hlen(jobs.ACCEPTED)
    assert "credits_reserved" not in await service.run(
        action="status", request_id=token
    )
    assert (await service.run(action="run", request_id=token))["status"] == "pending"
    assert service.wallet.paid == 21 and len(service.submissions) == 1


async def test_invalid_submission_id_keeps_reservation_and_guidance(
    service, monkeypatch
):
    token = (await service.run(**PREPARE))["request_id"]
    respond = service.respond
    monkeypatch.setattr(
        service,
        "respond",
        lambda req: (
            {"request_id": "/bad"} if req.url.path == "/" + MODEL else respond(req)
        ),
    )
    error = (await service.run(action="run", request_id=token))["error"]
    assert "reserved" in error and "Do not resubmit" in error and "status" in error
    assert (
        (await service.run(action="status", request_id=token))["credits_reserved"]
        == service.wallet.paid
        == 21
    )


async def test_status_rechecks_a_concurrently_published_receipt(service, monkeypatch):
    token = (await service.run(**PREPARE))["request_id"]
    delayed = []

    async def defer(dispatch, request_id):
        delayed.append((dispatch, request_id))

    monkeypatch.setattr(handoff.Dispatch, "register", defer)
    await service.run(action="run", request_id=token)
    service.state = "COMPLETED"
    read = service.store.hget

    async def race(key, field):
        staged = await read(key, field)
        if key == jobs.ACCEPTED:
            assert staged.startswith("dispatch:")
            dispatch, request_id = delayed.pop()
            await dispatch.confirm(request_id)
        return staged

    monkeypatch.setattr(service.store, "hget", race)
    assert (await service.run(action="status", request_id=token))[
        "status"
    ] == "succeeded"


async def test_busy_receipt_reports_completed_output_while_billing_pending(service):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    service.state, service.billed = "COMPLETED", None
    await service.reconcile()
    (key,) = await service.store.zrange(jobs.PENDING, 0, -1)
    async with service.store.lock(key + ":saving"):
        result = await service.run(action="status", request_id=token)
    assert result["status"] == "succeeded" and result["credits_reserved"] == 21
    assert result["files"] == ["workspace://movie.mp4"]


@pytest.mark.parametrize("delivery_failed", [True, False])
async def test_expired_worker_cannot_move_or_remove_newer_retry(
    service, monkeypatch, delivery_failed
):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    (key,) = await service.store.zrange(jobs.PENDING, 0, -1)
    service.state = "COMPLETED"
    if delivery_failed:
        service.stored.side_effect = ValueError("quota")
    save = settlement.save_record
    newer_due = settlement.time.time() + 900

    async def expire_after_checkpoint(key, value, ttl):
        await save(key, value, ttl)
        if "delivery_error" in value.result or not value.delivery_pending:
            await service.store.set(key + ":saving", "other-worker", ex=300)
            await service.store.zadd(jobs.PENDING, {key: newer_due})

    monkeypatch.setattr(settlement, "save_record", expire_after_checkpoint)
    await service.reconcile()
    assert await service.store.get(key + ":saving") == "other-worker"
    assert await service.store.zscore(jobs.PENDING, key) == newer_due
    assert service.wallet.debits == [21, -6]


async def test_expired_worker_cannot_overwrite_newer_receipt(service, monkeypatch):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    (key,) = await service.store.zrange(jobs.PENDING, 0, -1)
    poll = jobs.Catalog.poll

    async def delayed(*args):
        service.state = "FAILED"
        older = await poll(*args)
        await service.store.delete(key + ":saving")
        monkeypatch.setattr(jobs.Catalog, "poll", poll)
        service.state = "COMPLETED"
        assert (await service.run(action="status", request_id=token))[
            "status"
        ] == "succeeded"
        return older

    monkeypatch.setattr(jobs.Catalog, "poll", delayed)
    await service.reconcile()
    assert (await service.run(action="status", request_id=token))[
        "status"
    ] == "succeeded"
    assert service.wallet.debits == [21, -6]
    assert not await service.store.zcard(jobs.PENDING)


@pytest.mark.parametrize(
    "failure",
    [
        503,
        {},
        {"billing_events": []},
        *({"billing_events": [], "has_more": value} for value in (True, None, 0, "")),
    ],
)
async def test_incomplete_billing_stays_pending_after_grace(
    service, monkeypatch, failure
):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    (key,) = await service.store.zrange(jobs.PENDING, 0, -1)
    assert await service.store.ttl(key) == -1
    service.state = "FAILED"
    respond = service.respond
    monkeypatch.setattr(settlement, "BILLING_WINDOW_SECONDS", 0)

    def unavailable(request):
        if request.url.path.endswith("billing-events"):
            return httpx.Response(failure) if isinstance(failure, int) else failure
        return respond(request)

    with monkeypatch.context() as lookup:
        lookup.setattr(service, "respond", unavailable)
        await service.reconcile()
    assert service.wallet.debits == [21]
    assert await service.store.ttl(key) == -1
    service.billed = "0.06"
    await service.reconcile()
    assert service.wallet.debits == [21, -12]
    assert 0 < await service.store.ttl(key) <= jobs.JOB_TTL
    assert not await service.store.zcard(jobs.PENDING)


async def test_oversized_download_preserves_the_rest_of_the_result(
    service, monkeypatch
):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    service.state = "COMPLETED"
    respond = service.respond
    movie = "https://cdn.fal.media/movie.mp4"
    text = "https://[docs]/page"

    def completed(request):
        if request.url.path.endswith("/requests/abc"):
            return {
                "text": text,
                "video": {"url": movie},
                "preview": "https://cdn.fal.media/preview.png",
            }
        return respond(request)

    monkeypatch.setattr(service, "respond", completed)
    service.stored.side_effect = [ResponseTooLargeError(100), "workspace://preview"]
    result = await service.run(action="status", request_id=token)
    assert result["text"] == text
    assert result["data"]["video"]["url"] == movie
    assert result["files"] == ["workspace://preview"]
    assert "size limit" in result["delivery_warning"]
    assert result["credits_charged"] == 15 and not await service.store.zcard(
        jobs.PENDING
    )
    assert await service.run(action="status", request_id=token) == result
    assert service.stored.await_count == 2


async def test_billing_settles_while_workspace_is_full(service):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    service.state = "COMPLETED"
    service.stored.side_effect = ValueError("quota")
    result = await service.run(action="status", request_id=token)
    assert result["credits_charged"] == 15 and result["delivery_error"]
    assert service.wallet.debits == [21, -6]
    assert await service.store.zcard(jobs.PENDING) == 1
    service.stored.side_effect = None
    await service.reconcile()
    result = await service.run(action="status", request_id=token)
    assert (
        result["files"] == ["workspace://movie.mp4"] and "delivery_error" not in result
    )
    assert service.wallet.debits == [21, -6]
    assert not await service.store.zcard(jobs.PENDING)


async def test_partial_multi_file_retry_reuses_saved_files(service):
    service.provider = "replicate"
    service.credential = replicate_credentials
    token = (
        await service.run(
            action="prepare", model_id="test/images", inputs={"num_outputs": 3}
        )
    )["request_id"]
    await service.run(action="run", request_id=token)
    files = [f"workspace://image{i}" for i in range(3)]
    service.stored.side_effect = [files[0], ValueError("quota"), files[1], files[2]]
    await service.reconcile()
    await service.reconcile()
    assert (await service.run(action="status", request_id=token))["files"] == files
    assert service.stored.await_count == 4
    assert not await service.store.zcard(jobs.PENDING)


async def test_saved_file_survives_failed_final_receipt_write(service, monkeypatch):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    service.state = "COMPLETED"
    save = settlement.save_record

    async def fail_last(key, value, ttl):
        if value.result and "files" in value.result:
            raise ConnectionError("receipt unavailable")
        await save(key, value, ttl)

    with monkeypatch.context() as failure:
        failure.setattr(settlement, "save_record", fail_last)
        await service.reconcile()
    await service.reconcile()
    assert (await service.run(action="status", request_id=token))["files"] == [
        "workspace://movie.mp4"
    ]
    service.stored.assert_awaited_once()
    assert service.wallet.debits == [21, -6]


async def test_required_nullable_and_composed_media(service, monkeypatch):
    service.credential = TEST_CREDENTIALS
    props = INPUT_SCHEMA["properties"]
    monkeypatch.setitem(props, "prompt", {"type": "string", "nullable": True})
    monkeypatch.setitem(
        props,
        "reference",
        {"anyOf": [{"type": "string", "format": "uri"}, {"type": "null"}]},
    )
    monkeypatch.setitem(
        OUTPUT_SCHEMA["properties"]["video"]["properties"],
        "url",
        {"allOf": [{"format": "uri"}]},
    )
    assert "error" in await service.run(**{**PREPARE, "inputs": {"duration": 4}})
    data = {"duration": 4, "prompt": None, "reference": "workspace://input"}
    service.stored.side_effect = [
        "https://example.org/img",
        "https://example.org/img",
        "workspace://clip",
    ]
    token = (await service.run(**{**PREPARE, "inputs": data}))["request_id"]
    await service.run(action="run", request_id=token)
    service.state = "COMPLETED"
    respond = service.respond

    def external(request):
        if request.url.path.endswith("/requests/abc"):
            return {"video": {"url": "https://example.org/clip"}}
        return respond(request)

    monkeypatch.setattr(service, "respond", external)
    assert (await service.run(action="status", request_id=token))["files"] == [
        "workspace://clip"
    ]


async def test_failed_acceptance_write_keeps_provider_id(service, monkeypatch):
    from redis.exceptions import TimeoutError as RedisTimeoutError

    token = (await service.run(**PREPARE))["request_id"]

    commit = handoff.hash_compare_and_set

    async def unavailable(*args, **kwargs):
        monkeypatch.setattr(handoff, "hash_compare_and_set", commit)
        raise RedisTimeoutError("acceptance write failed before staging")

    monkeypatch.setattr(handoff, "hash_compare_and_set", unavailable)
    assert (await service.run(action="run", request_id=token))["status"] == "pending"
    service.state = "COMPLETED"
    await service.reconcile()
    result = await service.run(action="status", request_id=token)
    assert result["status"] == "succeeded" and result["credits_charged"] == 15
    assert len(service.submissions) == 1 and service.wallet.debits == [21, -6]


async def test_status_recovers_after_interrupted_acceptance(service, monkeypatch):
    from redis.exceptions import TimeoutError as RedisTimeoutError

    token = (await service.run(**PREPARE))["request_id"]

    async def fail(*args, **kwargs):
        raise RedisTimeoutError("temporary registration failure")

    with monkeypatch.context() as failure:
        failure.setattr(handoff, "register_pending_item", fail)
        result = await service.run(action="run", request_id=token)
    assert result["status"] == "pending"
    assert await service.store.hlen(jobs.ACCEPTED) == 1
    service.state = "COMPLETED"
    assert (await service.run(action="status", request_id=token))[
        "credits_charged"
    ] == 15
    assert not await service.store.hlen(jobs.ACCEPTED)
    assert len(service.submissions) == 1


@pytest.mark.parametrize("malformed", [True, False, None])
async def test_delivery_continues_when_billing_or_refund_fails(
    service, monkeypatch, malformed
):
    from backend.copilot.model_catalog import actions

    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    service.state = "COMPLETED"
    respond = service.respond

    def incomplete(request):
        return [] if request.url.path.endswith("billing-events") else respond(request)

    async def unavailable(*args):
        if malformed is None:
            await asyncio.Event().wait()
        raise ConnectionError("wallet unavailable")

    with monkeypatch.context() as failure:
        if malformed:
            failure.setattr(service, "respond", incomplete)
        else:
            failure.setattr(settlement, "REFUND_TIMEOUT", 0)
            failure.setattr(actions, "refund_model_run", unavailable)
        result = await service.run(action="status", request_id=token)
    assert result["files"] == ["workspace://movie.mp4"]
    assert result["credits_reserved"] == 21 and service.wallet.paid == 21
    assert await service.store.zcard(jobs.PENDING) == 1
    if not malformed:
        service.billed = "0.06"
    await service.reconcile()
    assert service.wallet.paid == 15
    service.stored.assert_awaited_once()


@pytest.mark.parametrize(
    ("missing", "allows_null"), [(True, True), (False, True), (False, False)]
)
async def test_replicate_nullable_output_is_distinct_from_missing(
    service, monkeypatch, missing, allows_null
):
    service.provider = "replicate"
    service.credential = replicate_credentials
    respond = service.respond

    def nullable(request):
        if request.url.path == "/v1/predictions/xyz":
            return (
                {"status": "succeeded"}
                if missing
                else {"status": "succeeded", "output": None}
            )
        data = respond(request)
        if request.url.path == "/v1/models/test/images":
            data["latest_version"]["openapi_schema"]["components"]["schemas"]["Output"][
                "nullable"
            ] = allows_null
        return data

    monkeypatch.setattr(service, "respond", nullable)
    token = (
        await service.run(
            action="prepare", model_id="test/images", inputs={"num_outputs": 1}
        )
    )["request_id"]
    await service.run(action="run", request_id=token)
    result = await service.run(action="status", request_id=token)
    if missing or not allows_null:
        assert result["delivery_error"]
    else:
        assert result["data"] is None and result["files"] == []


async def test_no_version_no_replicate_submission(service, monkeypatch):
    service.provider = "replicate"
    service.credential = replicate_credentials
    respond = service.respond

    def no_version(request):
        data = respond(request)
        if request.url.path == "/v1/models/test/images":
            del data["latest_version"]["id"]
        return data

    monkeypatch.setattr(service, "respond", no_version)
    result = await service.run(
        action="prepare", model_id="test/images", inputs={"num_outputs": 1}
    )
    assert "error" in result and not service.submissions and not service.wallet.debits


async def test_workspace_write_survives_lost_checkpoint(service, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from backend.copilot.model_catalog import media
    from backend.util import file, workspace

    files = {}

    async def write(*, content, filename, metadata, **kwargs):
        assert filename not in files
        files[filename] = SimpleNamespace(
            id=str(len(files)), mime_type="video/mp4", metadata=metadata
        )
        return files[filename]

    manager = SimpleNamespace(
        get_file_info_by_path=AsyncMock(side_effect=files.get), write_file=write
    )
    download = AsyncMock(return_value=SimpleNamespace(content=b"video"))
    monkeypatch.setattr(workspace, "WorkspaceManager", lambda *a, **kw: manager)
    monkeypatch.setattr(file, "_expert_workspace_scope", AsyncMock(return_value=None))
    monkeypatch.setattr(file, "Requests", lambda: SimpleNamespace(get=download))
    monkeypatch.setattr(file, "scan_content_safe", AsyncMock())
    monkeypatch.setattr(media, "store_media_file", file.store_media_file)
    store = service.store.set

    async def fail_checkpoint(key, *args, **kwargs):
        if ":file:" in key:
            raise ConnectionError("lost checkpoint after workspace commit")
        return await store(key, *args, **kwargs)

    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    service.state = "COMPLETED"
    with monkeypatch.context() as failure:
        failure.setattr(service.store, "set", fail_checkpoint)
        await service.reconcile()
    assert len(files) == 1 and await service.store.zcard(jobs.PENDING) == 1
    await service.reconcile()
    result = await service.run(action="status", request_id=token)
    assert result["files"] == ["workspace://0#video/mp4"]
    download.assert_awaited_once()
    assert len(files) == 1 and service.wallet.debits == [21, -6]

    # A separate job returning the same source must own its own file.
    second = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=second)
    assert (await service.run(action="status", request_id=second))["files"] == [
        "workspace://1#video/mp4"
    ]
    assert len(files) == 2


async def test_unreadable_receipt_yields_its_place_to_other_jobs(service):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    service.state = "COMPLETED"
    await service.store.set("broken", "invalid")
    await service.store.zadd(jobs.PENDING, {"broken": 0})
    await service.reconcile()
    assert await service.store.zscore(jobs.PENDING, "broken") > 1
    assert service.wallet.debits == [21, -6]


async def test_failed_replicate_delivery_backs_off_and_expires(service, monkeypatch):
    service.provider = "replicate"
    service.credential = replicate_credentials
    token = (
        await service.run(
            action="prepare", model_id="test/images", inputs={"num_outputs": 3}
        )
    )["request_id"]
    await service.run(action="run", request_id=token)
    service.stored.side_effect = ["workspace://first", TimeoutError(), TimeoutError()]
    await service.reconcile()
    (key,) = await service.store.zrange(jobs.PENDING, 0, -1)
    first = await service.store.zscore(jobs.PENDING, key)
    with monkeypatch.context() as stale:
        stale.setattr(service.store, "zrangebyscore", AsyncMock(return_value=[key]))
        await model_billing.settle_pending_runs()
    assert await service.store.zscore(jobs.PENDING, key) == first
    assert service.stored.await_count == 2
    monkeypatch.setattr(settlement, "time", SimpleNamespace(time=lambda: first + 1))
    await model_billing.settle_pending_runs()
    assert service.stored.await_count == 3
    assert await service.store.zscore(jobs.PENDING, key) > first + 30
    monkeypatch.setattr(settlement, "REPLICATE_OUTPUT_TTL", 0)
    monkeypatch.setattr(jobs.Catalog, "output", AsyncMock(side_effect=ValueError))
    await service.reconcile()
    result = await service.run(action="status", request_id=token)
    assert "window closed" in result["delivery_error"]
    assert result["files"] == ["workspace://first"]
    assert not await service.store.zcard(jobs.PENDING)
    assert service.wallet.debits == [2] and len(service.submissions) == 1


async def test_missing_provider_job_does_not_suggest_resubmitting(service, monkeypatch):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    respond = service.respond

    def unavailable(request):
        if request.url.path.endswith("/status"):
            return httpx.Response(404)
        return respond(request)

    monkeypatch.setattr(service, "respond", unavailable)
    result = await service.run(action="status", request_id=token)
    assert "Fal" in result["error"] and "Do not resubmit" in result["error"]
    assert service.wallet.debits == [21] and len(service.submissions) == 1
