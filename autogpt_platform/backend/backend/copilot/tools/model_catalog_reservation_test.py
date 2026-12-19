"""Exercise the wallet-to-dispatch boundary via expert chat calls."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from backend.copilot import model_billing
from backend.copilot.model_catalog import jobs, reservations
from backend.data import expert_spend
from backend.data.credit import (
    CreditTransaction,
    CreditTransactionType,
    UsageTransactionMetadata,
    UserCredit,
    model_refund_key,
)
from backend.util.exceptions import InsufficientBalanceError

from ._model_catalog_fixtures import MODEL, PREPARE
from ._model_catalog_fixtures import catalog_service as catalog_service

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.mark.parametrize("operation", ["meter_model_credits", "meter_model_spend"])
async def test_stop_during_reservation_refunds_without_dispatch(
    service, monkeypatch, operation
):
    token = (await service.run(**PREPARE))["request_id"]
    started = asyncio.Event()
    resume = asyncio.Event()
    original = getattr(model_billing, operation)

    async def pause(*args, **kwargs):
        started.set()
        await resume.wait()
        return await original(*args, **kwargs)

    monkeypatch.setattr(model_billing, operation, pause)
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
    for window in expert_spend.ALL_WINDOWS:
        assert await expert_spend.get_spend("video-expert", window) == 0
    assert (await service.run(action="run", request_id=token))["status"] == "pending"
    assert service.wallet.paid == 21 and len(service.submissions) == 1


async def test_abandoned_reservation_refunds_after_a_worker_stops(service, monkeypatch):
    token = (await service.run(**PREPARE))["request_id"]

    async def lost(*args, **kwargs):
        raise ConnectionError("worker unavailable")

    with monkeypatch.context() as failure:
        failure.setattr(jobs.Jobs, "submit", lost)
        failure.setattr(model_billing, "refund_model_run", lost)
        assert "error" in await service.run(action="run", request_id=token)
    assert service.wallet.paid == 21 and not service.submissions
    await service.reconcile()
    assert service.wallet.paid == 21
    monkeypatch.setattr(reservations, "RESERVATION_TIMEOUT", 0)
    with monkeypatch.context() as outage:
        outage.setattr(model_billing, "refund_model_run", lost)
        await service.reconcile()
    (staged,) = await service.store.hvals(reservations.RESERVATIONS)
    assert staged.startswith("cancel:") and service.wallet.debits == [21]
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
    with monkeypatch.context() as outage:
        outage.setattr(
            model_billing, "refund_model_run", AsyncMock(side_effect=ConnectionError)
        )
        assert "error" in await service.run(action="run", request_id=token)
    assert service.wallet.paid == 21
    monkeypatch.setattr(reservations, "RESERVATION_TIMEOUT", 0)
    await service.reconcile()
    await service.reconcile()
    assert service.wallet.debits == [21, -21]
    assert not await service.store.hlen(reservations.RESERVATIONS)


async def test_catalog_sets_explicit_wallet_actions_for_charge_and_refund(
    service, monkeypatch
):
    wallet = UserCredit()
    post = AsyncMock(return_value=(1000, "tx"))
    top_up = AsyncMock()
    monkeypatch.setattr(wallet, "_add_transaction", post)
    monkeypatch.setattr(wallet, "_auto_top_up_after_spend", top_up)
    monkeypatch.setattr(service.wallet, "spend_credits", wallet.spend_credits)
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    service.state = "COMPLETED"
    result = await service.run(action="status", request_id=token)
    assert result["credits_charged"] == 15
    charge, refund = [call.kwargs for call in post.await_args_list]
    assert (charge["amount"], refund["amount"]) == (-21, 6)
    assert charge["transaction_key"] == "reservation:" + refund["transaction_key"]
    top_up.assert_not_awaited()


async def test_recovery_requires_original_user_and_exact_debit(monkeypatch):
    wallet = UserCredit()
    transactions = AsyncMock(return_value=(1000, "tx"))
    monkeypatch.setattr(wallet, "_add_transaction", transactions)
    top_up = AsyncMock()
    monkeypatch.setattr(wallet, "_auto_top_up_after_spend", top_up)
    monkeypatch.setattr(wallet, "_get_credits", AsyncMock(return_value=(1000, None)))
    lookup = AsyncMock(return_value=None)
    fence = AsyncMock()
    monkeypatch.setattr(
        CreditTransaction, "prisma", lambda: MagicMock(find_first=lookup, create=fence)
    )
    meta = UsageTransactionMetadata(
        reason="renamed label",
        reservation_action="reserve",
        chat_session_id="chat",
        node_exec_id="run",
    )
    with pytest.raises(ValueError, match="Invalid credit reservation"):
        await wallet.spend_credits("user", -21, meta)
    transactions.assert_not_awaited()
    await wallet.spend_credits("user", 21, meta)
    debit = transactions.await_args.kwargs["transaction_key"]
    meta.reservation_action = "recover"
    await wallet.spend_credits("user", -21, meta)
    lookup.assert_awaited_once_with(
        where={
            "userId": "user",
            "transactionKey": debit,
            "amount": -21,
            "isActive": True,
            "type": CreditTransactionType.USAGE,
        }
    )
    assert transactions.await_count == 1
    fence.assert_awaited_once_with(
        data={
            "userId": "user",
            "transactionKey": debit,
            "type": CreditTransactionType.USAGE,
            "amount": 0,
            "isActive": False,
        }
    )
    lookup.return_value = object()
    await wallet.spend_credits("user", -21, meta)
    assert transactions.await_count == 2
    assert transactions.await_args.kwargs["amount"] == 21
    assert transactions.await_args.kwargs["transaction_key"] != debit
    meta.reservation_action = "refund"
    meta.node_exec_id = "completed"
    await wallet.spend_credits("user", -5, meta)
    top_up.assert_not_awaited()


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


async def test_refusing_one_reservation_keeps_the_other_recoverable(
    service, monkeypatch
):
    first = (await service.run(**PREPARE))["request_id"]
    second = (await service.run(**PREPARE))["request_id"]
    with monkeypatch.context() as outage:
        outage.setattr(jobs.Jobs, "submit", AsyncMock(side_effect=ConnectionError))
        outage.setattr(
            model_billing, "refund_model_run", AsyncMock(side_effect=ConnectionError)
        )
        assert "error" in await service.run(action="run", request_id=first)
    with monkeypatch.context() as refusal:
        refusal.setattr(
            service.wallet,
            "spend_credits",
            AsyncMock(
                side_effect=InsufficientBalanceError("Insufficient", "user", 0, -21)
            ),
        )
        assert (
            "Insufficient"
            in (await service.run(action="run", request_id=second))["error"]
        )
    assert service.wallet.debits == [21]
    monkeypatch.setattr(reservations, "RESERVATION_TIMEOUT", 0)
    await service.reconcile()
    assert service.wallet.debits == [21, -21]
    assert not service.submissions


async def test_recovery_before_metering_fences_the_delayed_contribution(
    service, monkeypatch
):
    token = (await service.run(**PREPARE))["request_id"]
    reserve = model_billing.meter_model_spend

    async def delayed(buckets, amount, operation_id):
        if amount < 0:
            return await reserve(buckets, amount, operation_id)
        await service.reconcile()
        await expert_spend.reset_weekly_spend("video-expert")
        await expert_spend.add_weekly_spend("video-expert", 5)
        await reserve(buckets, amount, operation_id)

    monkeypatch.setattr(reservations, "RESERVATION_TIMEOUT", 0)
    monkeypatch.setattr(model_billing, "meter_model_spend", delayed)
    monkeypatch.setattr(model_billing, "_cancel", AsyncMock())
    assert "error" in await service.run(action="run", request_id=token)
    assert service.wallet.debits == [21, -21] and not service.submissions
    for window in expert_spend.ALL_WINDOWS:
        assert await expert_spend.get_spend("video-expert", window) == 5


async def test_last_credit_debit_can_be_retried_after_a_lost_response(monkeypatch):
    wallet = UserCredit()
    meta = UsageTransactionMetadata(
        reason="renamed label",
        reservation_action="reserve",
        chat_session_id="chat",
        node_exec_id="run",
    )
    transactions = AsyncMock(
        side_effect=[
            (0, "tx"),
            InsufficientBalanceError("Insufficient", "user", 0, -21),
            InsufficientBalanceError("Insufficient", "user", 0, -21),
        ]
    )
    monkeypatch.setattr(wallet, "_add_transaction", transactions)
    monkeypatch.setattr(wallet, "_get_credits", AsyncMock(return_value=(0, None)))
    top_up = AsyncMock()
    monkeypatch.setattr(wallet, "_auto_top_up_after_spend", top_up)
    lookup = AsyncMock(side_effect=[object(), None])
    monkeypatch.setattr(
        CreditTransaction, "prisma", lambda: MagicMock(find_first=lookup)
    )
    assert await wallet.spend_credits("user", 21, meta) == 0
    assert await wallet.spend_credits("user", 21, meta) == 0
    lookup.assert_awaited_once_with(
        where={
            "userId": "user",
            "amount": -21,
            "type": CreditTransactionType.USAGE,
            "isActive": True,
            "transactionKey": "reservation:" + model_refund_key("user", "chat", "run"),
        }
    )
    top_up.assert_not_awaited()
    meta.node_exec_id = "unpaid"
    with pytest.raises(InsufficientBalanceError):
        await wallet.spend_credits("user", 21, meta)


async def test_cancelled_wallet_key_cannot_count_as_a_late_debit(monkeypatch):
    from prisma.errors import UniqueViolationError

    wallet = UserCredit()
    meta = UsageTransactionMetadata(
        reason="renamed label",
        reservation_action="recover",
        chat_session_id="chat",
        node_exec_id="run",
    )
    duplicate = UniqueViolationError({"error": "duplicate", "user_facing_error": {}})
    ledger = MagicMock(find_first=AsyncMock(return_value=None), create=AsyncMock())
    monkeypatch.setattr(CreditTransaction, "prisma", lambda: ledger)
    monkeypatch.setattr(wallet, "_get_credits", AsyncMock(return_value=(21, None)))
    post = AsyncMock(side_effect=duplicate)
    monkeypatch.setattr(wallet, "_add_transaction", post)
    assert await wallet.spend_credits("user", -21, meta) == 21
    post.assert_not_called()
    meta.reservation_action = "reserve"
    with pytest.raises(UniqueViolationError):
        await wallet.spend_credits("user", 21, meta)
    assert (
        post.await_args.kwargs["transaction_key"]
        == ledger.create.await_args.kwargs["data"]["transactionKey"]
    )
