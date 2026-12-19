"""A short-lived, encrypted quote and a separate single-submission receipt."""

import asyncio
import json
import logging
import secrets
import time
from decimal import Decimal

from aiohttp import ClientConnectorError
from pydantic import BaseModel
from redis.asyncio.lock import Lock as AsyncRedisLock

from backend.data.execution import ExecutionContext
from backend.data.redis_client import get_redis_async
from backend.data.redis_helpers import (
    as_str,
    register_pending_item,
    string_compare_and_set,
)
from backend.util.request import HTTPClientError, HTTPServerError, UnresolvableHostError
from backend.util.settings import Settings

from .costs import credits
from .handoff import Dispatch, job_key
from .media import resolve_inputs
from .providers import Catalog
from .reservations import Reservation
from .schema import ModelSpec, Schema
from .settlement import (
    ACCEPTED,
    JOB_ATTEMPT_TIMEOUT,
    JOB_TTL,
    PENDING,
    Receipt,
    Refund,
    advance_job,
    digest,
    read_record,
    save_record,
)

logger = logging.getLogger(__name__)
QUOTE_TTL = 600
MAX_INPUT_CHARS = 256_000
QUOTE_EXPIRED = (
    "Unknown or expired request in this chat. Check the request ID and connection. "
    "If the quote expired, use prepare again before running the model."
)


class AlreadySubmitted(ValueError):
    """A repeat run should collect the existing job, even after quote expiry."""


class Quote(BaseModel):
    model: str
    inputs: Schema
    fingerprint: str
    usd: Decimal
    outputs: Schema


def _key(
    context: ExecutionContext, credential_id: str, provider: str, token: object
) -> str:
    if not context.session_id or not isinstance(token, str) or len(token) != 32:
        raise ValueError("Use the request ID returned by prepare in this chat.")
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
        self.reservation: Reservation | None = None
        self.submitted = False

    def key(self, token: str) -> str:
        return _key(self.context, self.credential_id, self.catalog.provider, token)

    @staticmethod
    async def quote_price(
        context: ExecutionContext, credential_id: str, provider: str, token: object
    ) -> int:
        key = _key(context, credential_id, provider, token)
        redis = await get_redis_async()
        if (
            await redis.exists(key + ":submitted")
            or await redis.hexists(ACCEPTED, job_key(key))
            or await redis.exists(job_key(key))
        ):
            raise AlreadySubmitted(
                "Already submitted. Use status with the same request ID."
            )
        return credits(
            Quote.model_validate(await read_record(key, missing=QUOTE_EXPIRED)).usd
        )

    @staticmethod
    async def verified_quote(
        context: ExecutionContext, credential_id: str, provider: str, token: object
    ) -> tuple[int, AsyncRedisLock]:
        if not Settings().config.model_catalog_runs_enabled:
            raise ValueError(
                "New model runs are paused. You can still check an existing request."
            )
        key = _key(context, credential_id, provider, token)
        redis = await get_redis_async()
        lock = redis.lock(key + ":debit", timeout=300, blocking=False)
        if not await lock.acquire():
            raise ValueError("Already running. Check status with the same request ID.")
        try:
            price = await Jobs.quote_price(context, credential_id, provider, token)
            return price, lock
        except BaseException:
            await lock.release()
            raise

    async def _validate(
        self, model: str, inputs: Schema, *, expected: str | None = None
    ) -> tuple[ModelSpec, Schema, Quote]:
        if len(json.dumps(inputs, allow_nan=False)) > MAX_INPUT_CHARS:
            raise ValueError("Use workspace files instead of large inline inputs.")
        spec = await self.catalog.describe(model)
        data = await resolve_inputs(
            inputs,
            self.context,
            spec.resolve(spec.inputs),
            require_file_ids=self.funded and self.catalog.provider == "fal",
        )
        await asyncio.to_thread(spec.validate_inputs, data)
        outputs = spec.resolve(spec.outputs)
        fingerprint = await asyncio.to_thread(
            digest, [spec.model_dump(), spec.definitions, data]
        )
        if expected is not None and fingerprint != expected:
            raise ValueError("Model or file changed. Prepare a new request.")
        usd = await self.catalog.price(spec, data) if self.funded else Decimal(0)
        if self.funded and credits(usd) <= 0:
            raise ValueError("The model did not return a positive price.")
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
        result: Schema = {
            "status": "prepared",
            "model": model,
            "request_id": token,
            "credits": credits(quote.usd),
            "payment": "platform" if self.funded else "personal key",
            "expires_in_seconds": QUOTE_TTL,
        }
        if self.funded and self.catalog.provider == "replicate":
            result["billing_notice"] = (
                "Canceling a running prediction costs the full quote. Failed predictions and those aborted before starting are refunded."
            )
        return result

    async def submit(self, token: str, debited: int) -> Schema:
        key = self.key(token)
        quote = Quote.model_validate(await read_record(key, missing=QUOTE_EXPIRED))
        if debited != credits(quote.usd):
            raise ValueError("The reserved credits do not match the quote.")
        spec, inputs, current = await self._validate(
            quote.model, quote.inputs, expected=quote.fingerprint
        )
        if current.usd != quote.usd:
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
            spend_ledgers=self.reservation.spend_ledgers if self.reservation else {},
            submitted_at=time.time(),
            model=quote.model,
            request_id="",
            node_exec_id=self.context.node_exec_id,
            usd=quote.usd,
            outputs=quote.outputs,
        )
        dispatch = Dispatch.prepare(key, receipt)
        webhook = dispatch.callback_url() if debited else None
        marker = key + ":submitted"
        claim = secrets.token_hex(16)
        if debited:
            if not self.reservation:
                raise ValueError("This reservation expired. Prepare a new request.")
            try:
                if not await self.reservation.transfer(dispatch.key, dispatch.staged):
                    raise ValueError(
                        "The reservation expired or was already submitted. Check status."
                    )
            except BaseException:
                # A lost acknowledgement may have transferred the debit. No
                # provider request has started, so return it to refund recovery.
                await self.reservation.transfer(
                    dispatch.key, dispatch.staged, restore=True
                )
                raise
        else:
            try:
                claimed = await redis.set(marker, claim, ex=JOB_TTL, nx=True)
            except BaseException:
                await string_compare_and_set(redis, marker, expected=claim, new=None)
                raise
            if not claimed:
                raise ValueError(
                    "Already submitted. Use status with the same request ID."
                )
        # A lost response or an interruption after dispatch does not prove
        # the provider rejected the work. Keep the debit through registration.
        may_have_run = True
        request_id = ""
        try:
            request_id = await self.catalog.submit(spec, inputs, webhook=webhook)
        except (ClientConnectorError, UnresolvableHostError):
            may_have_run = False
            raise
        except (HTTPClientError, HTTPServerError) as exc:
            status = exc.status_code
            may_have_run = not (400 <= status < 500 and status != 408)
            if not may_have_run:
                raise
            raise ValueError(self._unconfirmed()) from None
        except (ValueError, KeyError, TypeError):
            raise ValueError(self._unconfirmed()) from None
        finally:
            if may_have_run:
                if debited and not request_id:
                    logger.error(f"Unconfirmed model dispatch: {dispatch.key}")
                self.submitted = True
            else:
                if debited and self.reservation:
                    await self.reservation.transfer(
                        dispatch.key, dispatch.staged, restore=True
                    )
                else:
                    await string_compare_and_set(
                        redis, marker, expected=claim, new=None
                    )

        await dispatch.register(request_id)
        return {
            "request_id": token,
            "status": "pending",
            "credits_reserved": debited,
            "next": "Call status with this request ID. Never resubmit.",
        }

    def _unconfirmed(self) -> str:
        if not self.funded:
            return "Submission is unconfirmed. Check your provider account before trying again. Do not resubmit."
        return "Submission is unconfirmed. The quote remains reserved. Do not resubmit. Check status or contact support with the original request ID."

    async def status(self, token: str, refund: Refund) -> Schema:
        key = job_key(self.key(token))
        redis = await get_redis_async()
        pending = {
            "status": "pending",
            "request_id": token,
            "next": "Check status again. Do not submit a new request.",
        }
        if not await redis.exists(key):
            staged = as_str(await redis.hget(ACCEPTED, key))
            reserved = None
            if staged and staged.startswith("dispatch:"):
                reserved = credits(Receipt.from_dispatch(staged).usd)
            elif staged:
                await register_pending_item(
                    redis, PENDING, key, ACCEPTED, due=time.time()
                )
            elif await redis.exists(self.key(token) + ":submitted"):
                # Only personal-key runs use the submitted marker.
                reserved = 0
            if reserved is not None and not await redis.exists(key):
                return {
                    "status": "unconfirmed",
                    "request_id": token,
                    "credits_reserved": reserved,
                    "next": self._unconfirmed(),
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
            return (
                {**receipt.result, "request_id": token} if receipt.result else pending
            )
        try:
            receipt = Receipt.model_validate(await read_record(key))
            async with asyncio.timeout(JOB_ATTEMPT_TIMEOUT):
                await advance_job(key, receipt, self.catalog, refund, lock.local.token)
            return (
                {**receipt.result, "request_id": token} if receipt.result else pending
            )
        finally:
            await lock.release()
