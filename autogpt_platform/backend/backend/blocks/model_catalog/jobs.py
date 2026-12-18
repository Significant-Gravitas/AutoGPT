"""A short-lived, encrypted quote and a separate single-submission receipt."""

import asyncio
import json
import logging
import secrets
import time
from collections.abc import Callable
from decimal import Decimal

from aiohttp import ClientConnectorError
from pydantic import BaseModel
from redis.asyncio.lock import Lock as AsyncRedisLock
from redis.exceptions import RedisError

from backend.data.execution import ExecutionContext
from backend.data.redis_client import get_redis_async
from backend.data.redis_helpers import (
    as_str,
    register_pending_item,
    string_compare_and_set,
)
from backend.util.encryption import JSONCryptor
from backend.util.request import HTTPClientError, HTTPServerError, UnresolvableHostError
from backend.util.settings import Settings

from .costs import credits
from .media import resolve_inputs
from .providers import Catalog
from .reservations import Reservation
from .schema import ModelSpec, Schema
from .settlement import (
    ACCEPTED,
    JOB_TTL,
    PENDING,
    Receipt,
    Refund,
    advance_job,
    digest,
    read_record,
    save_record,
)

QUOTE_TTL = 600
logger = logging.getLogger(__name__)


class Quote(BaseModel):
    model: str
    inputs: Schema
    fingerprint: str
    usd: Decimal
    outputs: Schema


def _key(
    context: ExecutionContext, credential_id: str, provider: str, token: str
) -> str:
    scope = digest(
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


class Jobs:
    def __init__(
        self,
        catalog: Catalog,
        context: ExecutionContext,
        credential_id: str,
        funded: bool,
        reservation: Reservation | None,
    ):
        self.catalog = catalog
        self.context = context
        self.credential_id = credential_id
        self.funded = funded
        self.reservation = reservation

    def key(self, token: str) -> str:
        return _key(self.context, self.credential_id, self.catalog.provider, token)

    @staticmethod
    async def quote_price(
        context: ExecutionContext, credential_id: str, provider: str, token: object
    ) -> int:
        if not context.session_id or not isinstance(token, str) or len(token) != 32:
            raise ValueError("Use the request ID returned by prepare in this chat.")
        key = _key(context, credential_id, provider, token)
        return credits(Quote.model_validate(await read_record(key)).usd)

    @staticmethod
    async def verified_quote(
        context: ExecutionContext, credential_id: str, provider: str, token: object
    ) -> tuple[int, AsyncRedisLock]:
        if not Settings().config.model_catalog_runs_enabled:
            raise ValueError(
                "New model runs are paused. You can still check an existing request."
            )
        price = await Jobs.quote_price(context, credential_id, provider, token)
        assert isinstance(token, str)
        key = _key(context, credential_id, provider, token)
        redis = await get_redis_async()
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
        fingerprint = digest([spec.model_dump(), spec.definitions, data])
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
        await save_record(self.key(token), quote, QUOTE_TTL)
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
        quote = Quote.model_validate(await read_record(key))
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
        marker = key + ":submitted"
        claim = f"dispatch:{debited}:{secrets.token_hex(16)}"
        try:
            claimed = await redis.set(marker, claim, ex=JOB_TTL, nx=True)
            if (
                claimed
                and debited
                and (not self.reservation or not await self.reservation.release())
            ):
                raise ValueError("This reservation expired. Prepare a new request.")
        except BaseException:
            await string_compare_and_set(redis, marker, expected=claim, new=None)
            raise
        if not claimed:
            raise ValueError("Already submitted. Use status with the same request ID.")
        submitted_at = time.time()
        # A lost response or an interruption after dispatch does not prove
        # the provider rejected the work. Keep the debit through registration.
        may_have_run = True
        try:
            request_id = await self.catalog.submit(spec, inputs)
        except (ClientConnectorError, UnresolvableHostError):
            may_have_run = False
            raise
        except (HTTPClientError, HTTPServerError) as exc:
            status = exc.status_code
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
                if self.reservation:
                    await self.reservation.register()
                await string_compare_and_set(redis, marker, expected=claim, new=None)

        receipt = Receipt(
            provider=self.catalog.provider,
            user_id=self.context.user_id,
            session_id=self.context.session_id,
            expert_id=self.context.expert_id,
            workspace_id=self.context.workspace_id,
            graph_exec_id=self.context.graph_exec_id,
            organization_id=self.context.organization_id,
            team_id=self.context.team_id,
            spend_buckets=self.reservation.spend_buckets if self.reservation else [],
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
                encrypted = JSONCryptor().encrypt(receipt.model_dump(mode="json"))
                due = receipt.submitted_at + 60
                try:
                    await redis.hset(ACCEPTED, job_key, encrypted)
                except RedisError:
                    # The scheduler may have moved the receipt after a lost ACK.
                    # Never overwrite a job that it already settled.
                    try:
                        await register_pending_item(
                            redis,
                            PENDING,
                            job_key,
                            ACCEPTED,
                            due=due,
                            fallback=encrypted,
                        )
                    except RedisError:
                        await redis.hsetnx(ACCEPTED, job_key, encrypted)
                    return
                try:
                    await register_pending_item(
                        redis, PENDING, job_key, ACCEPTED, due=due
                    )
                except Exception:
                    logger.exception(
                        "Accepted model job queued for registration recovery: %s",
                        job_key,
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
            await save_record(job_key, receipt, JOB_TTL)
        return {
            "request_id": token,
            "status": "pending",
            "credits_reserved": debited,
            "next": "Call status with this request ID. Never resubmit.",
        }

    async def status(self, token: str, refund: Refund) -> Schema:
        key = _job_key(self.key(token))
        redis = await get_redis_async()
        pending = {
            "status": "pending",
            "request_id": token,
            "next": "Check status again. Do not submit a new request.",
        }
        if not await redis.exists(key):
            marker = as_str(await redis.get(self.key(token) + ":submitted"))
            if await redis.hexists(ACCEPTED, key):
                await register_pending_item(
                    redis, PENDING, key, ACCEPTED, due=time.time()
                )
            if marker is not None and not await redis.exists(key):
                return {
                    "status": "unconfirmed",
                    "request_id": token,
                    "credits_reserved": int(
                        marker.split(":")[1]
                        if marker.startswith("dispatch:")
                        else marker
                    ),
                    "next": "Submission is unconfirmed. Do not resubmit. Contact support with this request ID.",
                }
        receipt = Receipt.model_validate(await read_record(key))
        if (
            receipt.result is not None
            and receipt.charged is not None
            and not receipt.delivery_pending
        ):
            return {**receipt.result, "request_id": token}
        lock = redis.lock(key + ":saving", timeout=300, blocking=False)
        if not await lock.acquire():
            return pending
        try:
            receipt = Receipt.model_validate(await read_record(key))
            async with asyncio.timeout(90):
                await advance_job(key, receipt, self.catalog, refund)
            return (
                {**receipt.result, "request_id": token} if receipt.result else pending
            )
        finally:
            await lock.release()
