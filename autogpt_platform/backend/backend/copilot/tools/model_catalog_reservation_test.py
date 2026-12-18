"""Exercise the wallet-to-dispatch boundary via expert chat calls."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from backend.blocks.model_catalog import jobs, reservations
from backend.copilot import model_billing
from backend.data import expert_spend
from backend.data.credit import CreditTransaction, UsageTransactionMetadata, UserCredit

from . import helpers
from ._model_catalog_fixtures import MODEL, PREPARE
from ._model_catalog_fixtures import catalog_service as catalog_service

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.mark.parametrize("operation", ["charge_credits", "reserve_expert_spend"])
async def test_stop_during_reservation_refunds_without_dispatch(
    service, monkeypatch, operation
):
    token = (await service.run(**PREPARE))["request_id"]
    started = asyncio.Event()
    resume = asyncio.Event()
    original = getattr(helpers, operation)

    async def pause(*args, **kwargs):
        started.set()
        await resume.wait()
        return await original(*args, **kwargs)

    monkeypatch.setattr(helpers, operation, pause)
    async with asyncio.timeout(15), asyncio.TaskGroup() as group:
        task = group.create_task(service.run(action="run", request_id=token))
        try:
            await started.wait()
            task.cancel()
        finally:
            resume.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not service.submissions and service.wallet.debits == [21, -21]
    assert not await service.store.hlen(reservations.RESERVATIONS)
    for window in ("day", "week"):
        assert await expert_spend.get_spend("video-expert", window) == 0
    assert (await service.run(action="run", request_id=token))["status"] == "pending"
    assert service.wallet.paid == 21 and len(service.submissions) == 1


async def test_abandoned_reservation_refunds_after_a_worker_stops(service, monkeypatch):
    token = (await service.run(**PREPARE))["request_id"]

    async def lost(*args, **kwargs):
        raise ConnectionError("worker unavailable")

    with monkeypatch.context() as failure:
        failure.setattr(helpers, "_collect_block_outputs", lost)
        failure.setattr(helpers, "refund_model_run", lost)
        assert "error" in await service.run(action="run", request_id=token)
    assert service.wallet.paid == 21 and not service.submissions
    await service.reconcile()
    assert service.wallet.paid == 21
    monkeypatch.setattr(reservations, "RESERVATION_TIMEOUT", 0)
    await service.reconcile()
    await service.reconcile()
    assert service.wallet.debits == [21, -21] and not service.submissions
    assert not await service.store.hlen(reservations.RESERVATIONS)
    assert await expert_spend.get_spend("video-expert", "week") == 0


async def test_rejection_with_refund_outage_is_recoverable(service, monkeypatch):
    token = (await service.run(**PREPARE))["request_id"]
    respond = service.respond

    def reject(request):
        if request.url.path == "/" + MODEL:
            return httpx.Response(400, json={})
        return respond(request)

    monkeypatch.setattr(service, "respond", reject)
    monkeypatch.setattr(
        helpers, "refund_model_run", AsyncMock(side_effect=ConnectionError)
    )
    assert "error" in await service.run(action="run", request_id=token)
    assert service.wallet.paid == 21
    monkeypatch.setattr(reservations, "RESERVATION_TIMEOUT", 0)
    await service.reconcile()
    await service.reconcile()
    assert service.wallet.debits == [21, -21]
    assert not await service.store.hlen(reservations.RESERVATIONS)


async def test_recovery_requires_original_user_and_exact_debit(monkeypatch):
    wallet = UserCredit()
    transactions = AsyncMock(return_value=(1000, "tx"))
    monkeypatch.setattr(wallet, "_add_transaction", transactions)
    monkeypatch.setattr(wallet, "_auto_top_up_after_spend", AsyncMock())
    monkeypatch.setattr(wallet, "_get_credits", AsyncMock(return_value=(1000, None)))
    lookup = AsyncMock(return_value=None)
    monkeypatch.setattr(
        CreditTransaction, "prisma", lambda: MagicMock(find_first=lookup)
    )
    meta = UsageTransactionMetadata(
        reason="copilot_model_reservation", chat_session_id="chat", node_exec_id="run"
    )
    await wallet.spend_credits("user", 21, meta)
    debit = transactions.await_args.kwargs["transaction_key"]
    meta.reason = "copilot_model_recovery"
    await wallet.spend_credits("user", -21, meta)
    lookup.assert_awaited_once_with(
        where={"userId": "user", "transactionKey": debit, "amount": -21}
    )
    assert transactions.await_count == 1
    lookup.return_value = object()
    await wallet.spend_credits("user", -21, meta)
    assert transactions.await_count == 2
    assert transactions.await_args.kwargs["amount"] == 21
    assert transactions.await_args.kwargs["transaction_key"] != debit


async def test_paid_status_bypasses_busy_save_lock_once_complete(service):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    service.state = "COMPLETED"
    result = await service.run(action="status", request_id=token)
    assert result["credits_charged"] == 15
    (key,) = await service.store.keys("*:job")
    await service.store.set(key + ":saving", "busy", ex=300)
    assert await service.run(action="status", request_id=token) == result
    service.stored.assert_awaited_once()


async def test_drain_keeps_status_and_settlement_available(service, monkeypatch):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    next_token = (await service.run(**PREPARE))["request_id"]
    monkeypatch.setattr(
        jobs,
        "Settings",
        lambda: MagicMock(config=MagicMock(model_catalog_runs_enabled=False)),
    )
    assert "paused" in (await service.run(action="run", request_id=next_token))["error"]
    service.state = "COMPLETED"
    await model_billing.settle_pending_runs()
    assert (await service.run(action="status", request_id=token))[
        "credits_charged"
    ] == 15
    assert len(service.submissions) == 1 and service.wallet.debits == [21, -6]
