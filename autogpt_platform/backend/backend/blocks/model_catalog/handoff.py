"""Persist accepted model jobs and recover funded submissions from callbacks."""

import asyncio
import hashlib
import logging
import re
import secrets
import time

from redis.exceptions import RedisError

from backend.data.redis_client import get_redis_async
from backend.data.redis_helpers import (
    as_str,
    hash_compare_and_set,
    register_pending_item,
)
from backend.util.encryption import JSONCryptor
from backend.util.settings import Settings

from .settlement import ACCEPTED, JOB_TTL, PENDING, Receipt

logger = logging.getLogger(__name__)


def job_key(key: str) -> str:
    # Redis Cluster hashes the text inside braces to the same slot as PENDING.
    return f"{{{PENDING}}}:{key}:job"


class Dispatch:
    def __init__(self, key: str, staged: str):
        self.key = key
        self.staged = staged

    @classmethod
    def prepare(cls, key: str, receipt: Receipt) -> "Dispatch":
        encrypted = JSONCryptor().encrypt(receipt.model_dump(mode="json"))
        return cls(job_key(key), "dispatch:" + encrypted)

    @property
    def receipt(self) -> Receipt:
        return Receipt.model_validate(
            JSONCryptor().decrypt(self.staged.removeprefix("dispatch:"))
        )

    @property
    def _secret(self) -> str:
        # Each encrypted record has a fresh random IV, including on a retry.
        return hashlib.sha256(self.staged.encode()).hexdigest()

    def callback_url(self) -> str | None:
        base = Settings().config.platform_base_url.rstrip("/")
        if not base.startswith("https://"):
            return None
        scope = self.key.split(":")[-2]
        return f"{base}/api/integrations/model-catalog/webhooks/{scope}{self._secret}/ingress"

    @classmethod
    async def for_callback(cls, token: str) -> "Dispatch | None":
        if not re.fullmatch(r"[0-9a-f]{128}", token):
            return None
        key = job_key("model-run:" + token[:64])
        staged = as_str(await (await get_redis_async()).hget(ACCEPTED, key))
        if not staged or not staged.startswith("dispatch:"):
            return None
        dispatch = cls(key, staged)
        return (
            dispatch if secrets.compare_digest(token[64:], dispatch._secret) else None
        )

    async def confirm(self, request_id: str) -> None:
        """The direct response and signed callback race for one transition."""
        receipt = self.receipt
        receipt.request_id = request_id
        encrypted = JSONCryptor().encrypt(receipt.model_dump(mode="json"))
        redis = await get_redis_async()
        for attempt in range(2):
            try:
                if not receipt.usd:
                    # Only chat polls personal jobs with the caller's own key.
                    # A lost Redis reply must not overwrite a later status.
                    await redis.set(self.key, encrypted, nx=True, ex=JOB_TTL)
                    return
                if not await hash_compare_and_set(
                    redis, ACCEPTED, self.key, expected=self.staged, new=encrypted
                ):
                    return
                break
            except RedisError:
                if attempt:
                    raise
        try:
            await register_pending_item(
                redis, PENDING, self.key, ACCEPTED, due=time.time()
            )
        except RedisError:
            logger.exception(
                "Accepted model job queued for registration recovery: %s", self.key
            )

    async def register(self, request_id: str) -> None:
        from backend.copilot.pending_messages import finish_despite_cancellation

        registration = asyncio.create_task(self.confirm(request_id))
        try:
            await asyncio.shield(registration)
        except asyncio.CancelledError:
            await finish_despite_cancellation(registration)
            raise
        except RedisError:
            if not self.receipt.usd:
                raise ValueError(
                    f"Your provider accepted request {request_id}. Check your provider account for the result. Do not resubmit."
                ) from None
            # The dispatch stays recoverable by the provider's signed callback.
            logger.error(f"Unconfirmed model dispatch: {self.key} (awaiting callback)")
            raise ValueError(
                "Submission is unconfirmed. Check status with the original request ID. Do not resubmit."
            ) from None
