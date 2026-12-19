"""Durable model receipts, settlement, and retryable workspace delivery."""

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import Awaitable, Callable
from decimal import Decimal

from aiohttp import ClientError
from jsonschema import Draft7Validator
from prometheus_client import Counter, Gauge
from pydantic import BaseModel, PrivateAttr
from redis.exceptions import LockNotOwnedError

from backend.data.execution import ExecutionContext
from backend.data.redis_client import get_redis_async
from backend.data.redis_helpers import (
    as_str,
    hash_delete_field_if_matches,
    register_pending_item,
    set_if_lease_owned,
    update_pending_if_lease_owned,
)
from backend.util.encryption import JSONCryptor
from backend.util.file import separate_exec_files
from backend.util.request import HTTPClientError, HTTPServerError

from .costs import credits
from .media import ModelDataTooComplex, normalize_output, save_output
from .providers import Catalog, Prediction, Provider
from .schema import Schema

JOB_TTL = 86400
REPLICATE_OUTPUT_TTL = 3600
STALE_DISPATCH_SECONDS = 3600
REFUND_RECHECK_SECONDS = 60
FILE_SAVE_TIMEOUT = 120
REFUND_TIMEOUT = 15
JOB_ATTEMPT_TIMEOUT = 240  # Leave time to release the 300-second receipt lock.
BILLING_WINDOW_SECONDS = 900
PENDING = "model-run:unsettled"
ACCEPTED = f"{{{PENDING}}}:accepted"
logger = logging.getLogger(__name__)
stale_dispatches = Gauge(
    "model_catalog_stale_dispatches",
    "Unconfirmed platform submissions holding credits for over an hour",
)
fal_quote_overages = Counter(
    "model_catalog_fal_quote_overages_total",
    "Fal catalog jobs billed above the quoted USD amount",
)


class Receipt(BaseModel):
    _lease_token: bytes = PrivateAttr()
    provider: Provider
    user_id: str
    session_id: str
    expert_id: str | None
    workspace_id: str
    graph_exec_id: str
    organization_id: str | None
    team_id: str | None
    spend_buckets: list[str] = []
    spend_ledgers: dict[str, int] = {}
    submitted_at: float
    completed_at: float | None = None
    settlement: int | None = None
    charged: int | None = None
    delivery_pending: bool = False
    delivery_failures: int = 0
    model: str
    request_id: str
    node_exec_id: str
    usd: Decimal
    outputs: Schema
    result: Schema | None = None

    @classmethod
    def from_dispatch(cls, staged: str) -> "Receipt":
        return cls.model_validate(
            JSONCryptor().decrypt(staged.removeprefix("dispatch:"))
        )


Refund = Callable[[Receipt, int], Awaitable[None]]


def digest(data: object) -> str:
    # Keep the canonical JSON byte stream without copying an entire media
    # payload into a second string and then a third, encoded buffer.
    result = hashlib.sha256()
    for part in json.JSONEncoder(sort_keys=True, allow_nan=False).iterencode(data):
        for offset in range(0, len(part), 65536):
            result.update(part[offset : offset + 65536].encode())
    return result.hexdigest()


async def save_record(key: str, value: BaseModel, ttl: int | None) -> None:
    redis = await get_redis_async()
    encrypted = JSONCryptor().encrypt(value.model_dump(mode="json"))
    if isinstance(value, Receipt):
        if not await set_if_lease_owned(
            redis, key, encrypted, key + ":saving", value._lease_token, ttl
        ):
            raise LockNotOwnedError("Model receipt lease expired")
    else:
        await redis.set(key, encrypted, ex=ttl)


async def read_record(
    key: str,
    *,
    missing: str = "Unknown or expired request in this chat. Check the request ID and connection.",
) -> Schema:
    raw = await (await get_redis_async()).get(key)
    if not raw:
        raise ValueError(missing)
    data = JSONCryptor().decrypt(raw.decode() if isinstance(raw, bytes) else raw)
    if not data:
        raise ValueError("This request could not be verified.")
    return data


async def _settle(key: str, receipt: Receipt, catalog: Catalog, refund: Refund) -> None:
    if receipt.result is None:
        raise ValueError("Missing terminal model result")
    held = credits(receipt.usd)
    if receipt.settlement is None:
        # Replicate can bill canceled work. Aborted predictions never started.
        actual = (
            Decimal(0)
            if receipt.result["status"] in ("failed", "aborted")
            else receipt.usd
        )
        if held and catalog.provider == "fal":
            try:
                billed = await catalog.billed(
                    receipt.model, receipt.request_id, receipt.submitted_at
                )
            except (
                ClientError,
                HTTPClientError,
                HTTPServerError,
                TimeoutError,
                ValueError,
                ArithmeticError,
                TypeError,
                KeyError,
            ):
                logger.warning("Fal billing lookup unavailable for %s", key)
                return
            if billed is not None:
                actual = billed
                if billed > receipt.usd:
                    fal_quote_overages.inc()
                    logger.warning(
                        f"Fal quote exceeded: model={receipt.model} quote_usd={receipt.usd} billed_usd={billed} job={key}"
                    )
            elif (
                time.time() - (receipt.completed_at or receipt.submitted_at)
                < BILLING_WINDOW_SECONDS
            ):
                return
        receipt.settlement = min(held, credits(actual))
        if receipt.settlement < held:
            # The wallet transaction is idempotent by execution, not amount.
            await save_record(key, receipt, None)
    if receipt.settlement < held:
        try:
            async with asyncio.timeout(REFUND_TIMEOUT):
                await refund(receipt, held - receipt.settlement)
        except Exception:
            logger.exception("Could not apply model refund for %s", key)
            receipt.result["billing"] = "Refund pending. Check status again."
            return
    receipt.charged = receipt.settlement
    receipt.result.pop("credits_reserved", None)
    receipt.result.pop("billing", None)
    receipt.result["credits_charged"] = receipt.charged


async def _deliver(
    key: str, receipt: Receipt, catalog: Catalog, prediction: Prediction | None
) -> None:
    if receipt.result is None:
        raise ValueError("Missing terminal model result")
    context = ExecutionContext(
        user_id=receipt.user_id,
        session_id=receipt.session_id,
        expert_id=receipt.expert_id,
        workspace_id=receipt.workspace_id,
        graph_exec_id=receipt.graph_exec_id,
        node_exec_id=receipt.node_exec_id,
        organization_id=receipt.organization_id,
        team_id=receipt.team_id,
    )
    redis = await get_redis_async()

    result = receipt.result

    async def save(url: str) -> str:
        checkpoint = key + ":file:" + digest(url)
        if await redis.exists(checkpoint):
            saved = (await read_record(checkpoint))["file"]
        else:
            async with asyncio.timeout(FILE_SAVE_TIMEOUT):
                saved = await save_output(url, context, digest(checkpoint))
            await redis.set(
                checkpoint, JSONCryptor().encrypt({"file": saved}), ex=JOB_TTL
            )
        files = result.setdefault("files", [])
        if saved not in files:
            files.append(saved)
            await save_record(key, receipt, None if receipt.usd else JOB_TTL)
        return saved

    try:
        # Leave room for polling, billing and the final receipt write under
        # the scheduler's lease. A retry resumes at the first missing file.
        async with asyncio.timeout(160):
            output = await catalog.output(receipt.model, receipt.request_id, prediction)
            if output is None and not Draft7Validator(receipt.outputs).is_valid(None):
                raise ValueError("The model requires a non-null output.")
            with separate_exec_files(receipt.graph_exec_id):
                receipt.result.update(
                    await normalize_output(output, receipt.outputs, save)
                )
    except ModelDataTooComplex as exc:
        receipt.delivery_pending = False
        receipt.result["delivery_error"] = str(exc)
    except Exception:
        logger.exception("Could not deliver model output for %s", key)
        receipt.delivery_failures += 1
        window = REPLICATE_OUTPUT_TTL if receipt.provider == "replicate" else JOB_TTL
        receipt.delivery_pending = (
            time.time() - (receipt.completed_at or receipt.submitted_at) < window
        )
        receipt.result["delivery_error"] = (
            "The output could not be saved. Check workspace storage and use status again."
            if receipt.delivery_pending
            else "The output could not be saved before the retrieval window closed."
        )
    else:
        receipt.delivery_pending = False
        receipt.result.pop("delivery_error", None)


async def _update_pending(
    key: str, lease_token: bytes, *, due: float | None = None
) -> None:
    await update_pending_if_lease_owned(
        await get_redis_async(), PENDING, key, key + ":saving", lease_token, due=due
    )


async def advance_job(
    key: str, receipt: Receipt, catalog: Catalog, refund: Refund, lease_token: bytes
) -> None:
    """Checkpoint terminal state, billing and delivery independently under the job lock."""
    receipt._lease_token = lease_token
    held = credits(receipt.usd)
    if receipt.charged is not None and not receipt.delivery_pending:
        if held:
            await _update_pending(key, lease_token)
        return
    prediction = None
    if receipt.result is None:
        prediction = await catalog.poll(receipt.model, receipt.request_id)
        if prediction.status == "pending":
            return
        receipt.completed_at = time.time()
        receipt.result = {"model": receipt.model, "status": prediction.status}
        if prediction.status == "canceled" and not prediction.started:
            receipt.settlement = 0
        receipt.delivery_pending = prediction.status == "succeeded"
        if held:
            receipt.result.update(
                credits_reserved=held, billing="Awaiting the final provider charge."
            )
        await save_record(key, receipt, None if held else JOB_TTL)
    if receipt.charged is None:
        await _settle(key, receipt, catalog, refund)
        if receipt.charged is not None and receipt.delivery_pending:
            await save_record(key, receipt, None if held else JOB_TTL)
    if receipt.delivery_pending:
        await _deliver(key, receipt, catalog, prediction)
    complete = receipt.charged is not None and not receipt.delivery_pending
    await save_record(key, receipt, JOB_TTL if complete or not held else None)
    if held and complete:
        await _update_pending(key, lease_token)
    elif held and receipt.charged is not None and receipt.delivery_pending:
        delay = 60 * 2 ** min(receipt.delivery_failures - 1, 3)
        await _update_pending(key, lease_token, due=time.time() + delay)


async def reconcile_jobs(
    catalogs: dict[Provider, Catalog],
    refund: Refund,
    already_refunded: Callable[[Receipt, int], Awaitable[bool]],
) -> None:
    """Finish billing even if the chat stopped before polling the provider."""
    redis = await get_redis_async()
    stale = 0
    now = time.time()
    # Share one time budget so a wallet outage cannot delay every delivery
    # by a full timeout per unconfirmed submission.
    loop = asyncio.get_running_loop()
    refund_deadline = loop.time() + REFUND_TIMEOUT
    async for accepted, value in redis.hscan_iter(ACCEPTED):
        staged = as_str(value) or ""
        if staged.startswith("dispatch:"):
            try:
                dispatch = Receipt.from_dispatch(staged)
            except Exception:
                logger.error("Unreadable model dispatch %s", accepted)
                continue
            age = now - dispatch.submitted_at
            if age >= REFUND_RECHECK_SECONDS and loop.time() < refund_deadline:
                try:
                    async with asyncio.timeout_at(refund_deadline):
                        if await already_refunded(dispatch, credits(dispatch.usd)):
                            await hash_delete_field_if_matches(
                                redis, ACCEPTED, as_str(accepted) or "", expected=staged
                            )
                            continue
                except Exception:
                    logger.exception("Could not verify model refund for %s", accepted)
            if age >= STALE_DISPATCH_SECONDS:
                stale += 1
            continue
        await register_pending_item(
            redis, PENDING, as_str(accepted) or "", ACCEPTED, due=time.time()
        )
    stale_dispatches.set(stale)
    keys = await redis.zrangebyscore(PENDING, 0, time.time(), start=0, num=100)
    limit = asyncio.Semaphore(8)

    async def check(key: str) -> None:
        async with limit:
            lock = redis.lock(key + ":saving", timeout=300, blocking=False)
            if not await lock.acquire():
                return
            try:
                due = await redis.zscore(PENDING, key)
                if due is None or due > time.time():
                    return
                if not await redis.exists(key):
                    logger.error("Missing model receipt before settlement: %s", key)
                    await _update_pending(key, lock.local.token)
                    return
                # Unreadable receipts must also yield their place in the batch.
                await _update_pending(key, lock.local.token, due=time.time() + 60)
                receipt = Receipt.model_validate(await read_record(key))
                async with asyncio.timeout(JOB_ATTEMPT_TIMEOUT):
                    await advance_job(
                        key,
                        receipt,
                        catalogs[receipt.provider],
                        refund,
                        lock.local.token,
                    )
            except Exception:
                logger.exception("Could not settle model receipt %s", key)
            finally:
                try:
                    await lock.release()
                except LockNotOwnedError:
                    logger.warning("Model receipt lease expired for %s", key)

    await asyncio.gather(
        *(
            check(key.decode() if isinstance(key, bytes) else key)
            for key in keys
            if isinstance(key, (bytes, str))
        )
    )
