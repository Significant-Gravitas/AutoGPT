"""A short-lived, encrypted quote and a separate single-submission receipt."""

import asyncio
import hashlib
import json
import logging
import secrets
import time
from collections.abc import Awaitable, Callable
from decimal import Decimal

import httpx
from pydantic import BaseModel
from redis.asyncio.lock import Lock as AsyncRedisLock

from backend.data.execution import ExecutionContext
from backend.data.redis_client import get_redis_async
from backend.data.redis_helpers import register_pending_item
from backend.util.encryption import JSONCryptor
from backend.util.file import separate_exec_files

from .costs import credits
from .media import normalize_output, resolve_inputs
from .providers import Catalog, Prediction, Provider
from .schema import ModelSpec, Schema

QUOTE_TTL = 600
JOB_TTL = 86400
BILLING_WINDOW_SECONDS = 900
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
    workspace_id: str
    graph_exec_id: str
    organization_id: str | None
    team_id: str | None
    spend_buckets: list[str] = []
    submitted_at: float
    completed_at: float | None = None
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
        spend_buckets: list[str],
    ):
        self.catalog = catalog
        self.context = context
        self.credential_id = credential_id
        self.funded = funded
        self.spend_buckets = spend_buckets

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
        if (
            not self.context.user_id
            or not self.context.workspace_id
            or not self.context.graph_exec_id
            or not self.context.session_id
            or not self.context.node_exec_id
        ):
            raise ValueError("Run models from a chat.")
        if not await redis.set(key + ":submitted", str(debited), ex=JOB_TTL, nx=True):
            raise ValueError("Already submitted. Use status with the same request ID.")
        submitted_at = time.time()
        # A lost response or an interruption after dispatch does not prove
        # the provider rejected the work. Keep the debit through registration.
        may_have_run = True
        try:
            request_id = await self.catalog.submit(spec, inputs)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
            may_have_run = False
            raise
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            may_have_run = not (400 <= status < 500 and status != 408)
            if not may_have_run:
                raise
            raise ValueError(
                "Submission is unconfirmed. The quote remains reserved. Do not resubmit."
            ) from None
        finally:
            if may_have_run:
                record(quote.usd)
            else:
                await redis.delete(key + ":submitted")

        receipt = Receipt(
            provider=self.catalog.provider,
            user_id=self.context.user_id,
            session_id=self.context.session_id,
            expert_id=self.context.expert_id,
            workspace_id=self.context.workspace_id,
            graph_exec_id=self.context.graph_exec_id,
            organization_id=self.context.organization_id,
            team_id=self.context.team_id,
            spend_buckets=self.spend_buckets,
            submitted_at=submitted_at,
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

            # Once accepted, finish registration before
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
        if not await redis.get(key):
            held = await redis.get(self.key(token) + ":submitted")
            if held is not None:
                return {
                    "status": "unconfirmed",
                    "request_id": token,
                    "credits_reserved": int(held),
                    "next": "Submission is unconfirmed. Do not resubmit. Contact support with this request ID.",
                }
        receipt = Receipt.model_validate(await _read(key))
        if receipt.result is not None:
            return {**receipt.result, "request_id": token}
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
            if receipt.result is None:
                await finish_job(key, receipt, self.catalog, prediction, refund)
            return {**(receipt.result or {}), "request_id": token}
        finally:
            await redis.delete(key + ":saving")


async def finish_job(
    key: str, receipt: Receipt, catalog: Catalog, prediction: Prediction, refund: Refund
) -> None:
    if receipt.result is None:
        receipt.completed_at = time.time()
        result: Schema = {"model": receipt.model, "status": prediction.status}
        if prediction.status == "succeeded":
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
            with separate_exec_files(receipt.graph_exec_id):
                result.update(
                    await normalize_output(prediction.output, receipt.outputs, context)
                )
        receipt.result = result

    held = credits(receipt.usd)
    actual = Decimal(0) if prediction.status == "failed" else receipt.usd
    if held and catalog.provider == "fal":
        billed = await catalog.billed(receipt.model, receipt.request_id)
        if billed is not None:
            actual = billed
        elif (
            time.time() - (receipt.completed_at or receipt.submitted_at)
            < BILLING_WINDOW_SECONDS
        ):
            receipt.result["credits_reserved"] = held
            receipt.result["billing"] = "Awaiting the final provider charge."
            await _save(key, receipt, JOB_TTL)
            return
    final = min(held, credits(actual))
    if final < held:
        await refund(receipt, held - final)
    receipt.charged = final
    receipt.result.pop("credits_reserved", None)
    receipt.result.pop("billing", None)
    receipt.result["credits_charged"] = final
    await _save(key, receipt, JOB_TTL)
    if held:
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
                    if receipt.result is None:
                        prediction = await catalog.poll(
                            receipt.model, receipt.request_id
                        )
                    else:
                        prediction = Prediction(
                            request_id=receipt.request_id,
                            status=receipt.result["status"],
                        )
                    if prediction.status != "pending":
                        await finish_job(key, receipt, catalog, prediction, refund)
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
