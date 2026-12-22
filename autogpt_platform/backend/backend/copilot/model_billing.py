"""Recover platform-funded generations without replaying chat or sending a new request."""

import asyncio

from backend.copilot.model_catalog.jobs import Jobs
from backend.copilot.model_catalog.providers import Catalog
from backend.copilot.model_catalog.reservations import Reservation, recover_reservations
from backend.copilot.model_catalog.schema import Schema
from backend.copilot.model_catalog.settlement import Receipt, reconcile_jobs
from backend.copilot.tree import meter_model_credits, model_spend_ledgers
from backend.data.credit import UsageTransactionMetadata, model_refund_key
from backend.data.db_accessors import credit_db
from backend.data.expert_spend import current_spend_buckets, meter_model_spend
from backend.integrations.credentials_store import (
    fal_credentials,
    replicate_credentials,
)
from backend.util.concurrency import finish_despite_cancellation
from backend.util.exceptions import InsufficientBalanceError
from backend.util.settings import Settings


async def refund_model_run(receipt: Receipt | Reservation, amount: int) -> None:
    await credit_db().spend_credits(
        user_id=receipt.user_id,
        cost=-amount,
        metadata=UsageTransactionMetadata(
            chat_session_id=receipt.session_id,
            node_exec_id=receipt.node_exec_id,
            input={"provider": receipt.provider},
            reservation_action=(
                "recover" if isinstance(receipt, Reservation) else "refund"
            ),
            reason=(
                "copilot_model_recovery"
                if isinstance(receipt, Reservation)
                else "copilot_model_refund"
            ),
        ),
    )
    await _return_spend(receipt, amount)


async def _return_spend(receipt: Receipt | Reservation, amount: int) -> None:
    await meter_model_credits(receipt.spend_ledgers, receipt.node_exec_id, -amount)
    if receipt.spend_buckets and Settings().config.enable_credit:
        await meter_model_spend(
            receipt.spend_buckets,
            -amount,
            operation_id=model_refund_key(
                receipt.user_id, receipt.session_id, receipt.node_exec_id
            ),
        )


async def _already_refunded(receipt: Receipt, amount: int) -> bool:
    if not await credit_db().model_refund_committed(
        receipt.user_id, receipt.session_id, receipt.node_exec_id, amount
    ):
        return False
    # The original Redis outage may also have interrupted the spend adjustment.
    await _return_spend(receipt, amount)
    return True


async def settle_pending_runs() -> None:
    await recover_reservations(refund_model_run)
    await reconcile_jobs(
        {
            "fal": Catalog("fal", fal_credentials.api_key),
            "replicate": Catalog("replicate", replicate_credentials.api_key),
        },
        refund_model_run,
        _already_refunded,
    )


async def submit_model_run(jobs: Jobs, token: str) -> Schema:
    """One lock per quote, one debit per attempt. After dispatch the receipt owns settlement."""
    cost, lock = await jobs.verified_quote(
        jobs.context, jobs.credential_id, jobs.catalog.provider, token
    )
    try:
        if jobs.funded != bool(cost):
            raise ValueError("The connection does not match the quote.")
        if not cost:
            return await jobs.submit(token, 0)
        context = jobs.context
        if not context.user_id or not context.session_id or not context.node_exec_id:
            raise ValueError("Run models from a chat.")
        reservation = Reservation(
            provider=jobs.catalog.provider,
            user_id=context.user_id,
            session_id=context.session_id,
            node_exec_id=context.node_exec_id,
            amount=cost,
            spend_ledgers=await model_spend_ledgers(context.user_id),
            spend_buckets=(
                current_spend_buckets(context.expert_id)
                if context.expert_id and Settings().config.enable_credit
                else []
            ),
        )
        await reservation.register()
        jobs.reservation = reservation
        charge = asyncio.create_task(_charge(reservation))
        try:
            await asyncio.shield(charge)
            return await jobs.submit(token, cost)
        finally:
            if not jobs.submitted:
                await finish_despite_cancellation(
                    asyncio.create_task(_cancel(charge, reservation))
                )
    finally:
        await lock.release()


async def _charge(item: Reservation) -> None:
    await credit_db().spend_credits(
        user_id=item.user_id,
        cost=item.amount,
        metadata=UsageTransactionMetadata(
            chat_session_id=item.session_id,
            node_exec_id=item.node_exec_id,
            input={"provider": item.provider},
            reservation_action="reserve",
            reason="copilot_model_reservation",
        ),
    )
    try:
        await meter_model_credits(item.spend_ledgers, item.node_exec_id, item.amount)
    finally:
        if item.spend_buckets:
            await meter_model_spend(
                item.spend_buckets,
                item.amount,
                model_refund_key(item.user_id, item.session_id, item.node_exec_id),
            )


async def _cancel(charge: asyncio.Task[None], item: Reservation) -> None:
    # A Stop can arrive before the wallet acknowledges the debit. Wait for
    # the outcome. Uncertain writes stay registered for the recovery worker.
    try:
        await charge
    except InsufficientBalanceError:
        await item.release()
        return
    except Exception:
        return
    await refund_model_run(item, item.amount)
    await item.release()
