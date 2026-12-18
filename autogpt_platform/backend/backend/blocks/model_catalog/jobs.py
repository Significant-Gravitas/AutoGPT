"""A short-lived, encrypted quote and a separate single-submission receipt."""

import asyncio
import hashlib
import json
import logging
import secrets
import time
from collections.abc import Awaitable, Callable
from decimal import Decimal

from pydantic import BaseModel
from redis.asyncio.lock import Lock as AsyncRedisLock

from backend.data.execution import ExecutionContext
from backend.data.redis_client import get_redis_async
from backend.data.redis_helpers import register_pending_item
from backend.util.encryption import JSONCryptor

from .costs import credits
from .media import normalize_output, resolve_inputs
from .providers import Catalog, Prediction, Provider
from .schema import ModelSpec, Schema

QUOTE_TTL = 600
JOB_TTL = 86400
PENDING = "model-run:unsettled"
logger = logging.getLogger(__name__)


class Quote(BaseModel):
    model: str
    inputs: Schema
    fingerprint: str
    usd: Decimal
    outputs: Schema


class Receipt(BaseModel):
    provider: Provider
    user_id: str
    session_id: str
    expert_id: str | None
    submitted_at: float
    charged: int | None = None
    model: str
    request_id: str
    node_exec_id: str
    usd: Decimal
    outputs: Schema
    result: Schema | None = None


Refund = Callable[[Receipt, int], Awaitable[None]]


def _digest(data: object) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _key(
    context: ExecutionContext, credential_id: str, provider: str, token: str
) -> str:
    scope = _digest(
        [
            context.user_id,
            context.organization_id,
            context.team_id,
            context.session_id,
            context.expert_id,
            credential_id,
            provider,
            token,
        ]
    )
    return f"model-run:{scope}"


def _job_key(key: str) -> str:
    # Redis Cluster hashes the text inside braces to the same slot as PENDING.
    return f"{{{PENDING}}}:{key}:job"


async def _save(key: str, value: BaseModel, ttl: int) -> None:
    redis = await get_redis_async()
    await redis.set(key, JSONCryptor().encrypt(value.model_dump(mode="json")), ex=ttl)


async def _read(key: str) -> Schema:
    raw = await (await get_redis_async()).get(key)
    if not raw:
        raise ValueError(
            "Unknown or expired request in this chat. Check the request ID and connection."
        )
    data = JSONCryptor().decrypt(raw.decode() if isinstance(raw, bytes) else raw)
    if not data:
        raise ValueError("This request could not be verified.")
    return data


class Jobs:
    def __init__(
        self,
        catalog: Catalog,
        context: ExecutionContext,
        credential_id: str,
        funded: bool,
    ):
        self.catalog = catalog
        self.context = context
        self.credential_id = credential_id
        self.funded = funded

    def key(self, token: str) -> str:
        return _key(self.context, self.credential_id, self.catalog.provider, token)

    @staticmethod
    async def verified_quote(
        context: ExecutionContext, credential_id: str, provider: str, token: object
    ) -> tuple[int, AsyncRedisLock]:
        if not context.session_id or not isinstance(token, str) or len(token) != 32:
            raise ValueError("Use the request ID returned by prepare in this chat.")
        key = _key(context, credential_id, provider, token)
        redis = await get_redis_async()
        price = credits(Quote.model_validate(await _read(key)).usd)
        lock = redis.lock(key + ":debit", timeout=300, blocking=False)
        if not await lock.acquire():
            raise ValueError("Already running. Check status with the same request ID.")
        try:
            if await redis.get(key + ":submitted"):
                raise ValueError(
                    "Already submitted. Use status with the same request ID."
                )
            return price, lock
        except BaseException:
            await lock.release()
            raise

    async def _validate(
        self, model: str, inputs: Schema
    ) -> tuple[ModelSpec, Schema, Quote]:
        if len(json.dumps(inputs, allow_nan=False)) > 256000:
            raise ValueError("Use workspace files instead of large inline inputs.")
        spec = await self.catalog.describe(model)
        data = await resolve_inputs(inputs, self.context, spec.resolve(spec.inputs))
        spec.validate_inputs(data)
        outputs = spec.resolve(spec.outputs)
        usd = await self.catalog.price(spec, data) if self.funded else Decimal(0)
        if self.funded and credits(usd) <= 0:
            raise ValueError("The model did not return a positive price.")
        fingerprint = _digest([spec.model_dump(), spec.definitions, data])
        return (
            spec,
            data,
            Quote(
                model=model,
                inputs=inputs,
                fingerprint=fingerprint,
                usd=usd,
                outputs=outputs,
            ),
        )

    async def prepare(self, model: str, inputs: Schema) -> Schema:
        _, _, quote = await self._validate(model, inputs)
        token = secrets.token_hex(16)
        await _save(self.key(token), quote, QUOTE_TTL)
        return {
            "status": "prepared",
            "model": model,
            "request_id": token,
            "credits": credits(quote.usd),
            "payment": "platform" if self.funded else "personal key",
            "expires_in_seconds": QUOTE_TTL,
        }

    async def submit(
        self, token: str, debited: int, record: Callable[[Decimal], None]
    ) -> Schema:
        key = self.key(token)
        quote = Quote.model_validate(await _read(key))
        if debited != credits(quote.usd):
            raise ValueError("The reserved credits do not match the quote.")
        spec, inputs, current = await self._validate(quote.model, quote.inputs)
        if current.fingerprint != quote.fingerprint or current.usd != quote.usd:
            raise ValueError("Model, file or price changed. Prepare a new request.")
        redis = await get_redis_async()
        if not await redis.set(key + ":submitted", "1", ex=JOB_TTL, nx=True):
            raise ValueError("Already submitted. Use status with the same request ID.")
        if (
            not self.context.user_id
            or not self.context.session_id
            or not self.context.node_exec_id
        ):
            raise ValueError("Run models from a chat.")
        request_id = await self.catalog.submit(spec, inputs)
        receipt = Receipt(
            provider=self.catalog.provider,
            user_id=self.context.user_id,
            session_id=self.context.session_id,
            expert_id=self.context.expert_id,
            submitted_at=time.time(),
            model=quote.model,
            request_id=request_id,
            node_exec_id=self.context.node_exec_id or "",
            usd=quote.usd,
            outputs=quote.outputs,
        )
        job_key = _job_key(key)
        if debited:
            from backend.copilot.pending_messages import finish_despite_cancellation

            async def register() -> None:
                await register_pending_item(
                    redis,
                    PENDING,
                    job_key,
                    JSONCryptor().encrypt(receipt.model_dump(mode="json")),
                    due=receipt.submitted_at + 60,
                    ttl=JOB_TTL,
                )
                record(quote.usd)

            # Once accepted, finish registration and metering together before
            # the chat runner settles a cancelled tool call.
            registration = asyncio.create_task(register())
            try:
                await asyncio.shield(registration)
            except asyncio.CancelledError:
                await finish_despite_cancellation(registration)
                raise
        else:
            await _save(job_key, receipt, JOB_TTL)
        return {
            "request_id": token,
            "status": "pending",
            "credits_reserved": debited,
            "next": "Call status with this request ID. Never resubmit.",
        }

    async def status(self, token: str, refund: Refund) -> Schema:
        key = _job_key(self.key(token))
        redis = await get_redis_async()
        if not await redis.get(key) and await redis.get(self.key(token) + ":submitted"):
            return {
                "status": "unconfirmed",
                "request_id": token,
                "next": "The provider has not confirmed submission. Do not resubmit.",
            }
        receipt = Receipt.model_validate(await _read(key))
        if receipt.result is not None:
            return receipt.result
        async with asyncio.timeout(30):
            prediction = await self.catalog.poll(receipt.model, receipt.request_id)
        pending = {
            "status": "pending",
            "request_id": token,
            "next": "Check status again. Do not submit a new request.",
        }
        if prediction.status == "pending":
            return pending
        if not await redis.set(key + ":saving", "1", nx=True, ex=300):
            return pending
        try:
            receipt = Receipt.model_validate(await _read(key))
            if receipt.result is not None:
                return receipt.result
            result: Schema = {
                "request_id": token,
                "model": receipt.model,
                "status": prediction.status,
            }
            if prediction.status == "succeeded":
                result.update(
                    await normalize_output(
                        prediction.output, receipt.outputs, self.context
                    )
                )
            await settle(key, receipt, self.catalog, prediction, refund)
            if receipt.charged is None:
                result["credits_reserved"] = credits(receipt.usd)
                result["billing"] = "Awaiting the final provider charge."
            else:
                result["credits_charged"] = receipt.charged
            receipt.result = result
            await _save(key, receipt, JOB_TTL)
            return result
        finally:
            await redis.delete(key + ":saving")


async def settle(
    key: str, receipt: Receipt, catalog: Catalog, prediction: Prediction, refund: Refund
) -> None:
    if receipt.charged is not None:
        return
    held = credits(receipt.usd)
    actual = Decimal(0) if prediction.status == "failed" else receipt.usd
    if held and catalog.provider == "fal":
        billed = await catalog.billed(receipt.model, receipt.request_id)
        if billed is not None:
            actual = billed
        elif (
            prediction.status == "succeeded"
            and time.time() - receipt.submitted_at < 900
        ):
            # Billing events can trail the queue. Keep the quote as a hard cap.
            return
    final = min(held, credits(actual))
    if final < held:
        await refund(receipt, held - final)
    receipt.charged = final
    if receipt.result is not None:
        receipt.result.pop("credits_reserved", None)
        receipt.result.pop("billing", None)
        receipt.result["credits_charged"] = final
    if held:
        await _save(key, receipt, JOB_TTL)
        await (await get_redis_async()).zrem(PENDING, key)


async def reconcile_jobs(catalogs: dict[Provider, Catalog], refund: Refund) -> None:
    """Finish billing even if the chat stopped before polling the provider."""
    redis = await get_redis_async()
    keys = await redis.zrangebyscore(PENDING, 0, time.time(), start=0, num=100)
    limit = asyncio.Semaphore(8)

    async def check(key: str) -> None:
        async with limit:
            if not await redis.set(key + ":saving", "1", nx=True, ex=300):
                return
            try:
                if not await redis.get(key):
                    logger.error("Model receipt expired before settlement: %s", key)
                    await redis.zrem(PENDING, key)
                    return
                receipt = Receipt.model_validate(await _read(key))
                if receipt.charged is not None:
                    await redis.zrem(PENDING, key)
                    return
                await redis.zadd(PENDING, {key: time.time() + 60})
                catalog = catalogs[receipt.provider]
                async with asyncio.timeout(60):
                    prediction = await catalog.poll(
                        receipt.model, receipt.request_id, include_output=False
                    )
                    if prediction.status != "pending":
                        await settle(key, receipt, catalog, prediction, refund)
            except Exception:
                logger.exception("Could not settle model receipt %s", key)
            finally:
                await redis.delete(key + ":saving")

    await asyncio.gather(
        *(
            check(key.decode() if isinstance(key, bytes) else key)
            for key in keys
            if isinstance(key, (bytes, str))
        )
    )
