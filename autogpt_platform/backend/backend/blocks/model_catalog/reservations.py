"""Protect the interval between the wallet debit and provider dispatch."""

import hashlib
import json
import logging
import time
from collections.abc import Awaitable, Callable

from pydantic import BaseModel, Field, PrivateAttr

from backend.data.redis_client import get_redis_async
from backend.data.redis_helpers import (
    as_str,
    hash_compare_and_set,
    hash_field_compare_and_delete,
    transfer_hash_item,
)
from backend.util.encryption import JSONCryptor

from .providers import Provider
from .settlement import ACCEPTED, PENDING

RESERVATIONS = f"{{{PENDING}}}:reservations"
RESERVATION_TIMEOUT = 300
logger = logging.getLogger(__name__)


class Reservation(BaseModel):
    provider: Provider
    user_id: str
    session_id: str
    node_exec_id: str
    amount: int
    spend_buckets: list[str]
    created: float = Field(default_factory=time.time)
    _record: str = PrivateAttr(default="")

    @property
    def key(self) -> str:
        return hashlib.sha256(
            json.dumps([self.user_id, self.session_id, self.node_exec_id]).encode()
        ).hexdigest()

    async def register(self) -> None:
        redis = await get_redis_async()
        self._record = JSONCryptor().encrypt(self.model_dump(mode="json"))
        if not await redis.hsetnx(RESERVATIONS, self.key, self._record):
            raise ValueError("The model reservation already exists.")

    async def transfer(self, key: str, staged: str, *, restore: bool = False) -> bool:
        reservation = (RESERVATIONS, self.key, self._record)
        dispatch = (ACCEPTED, key, staged)
        return await transfer_hash_item(
            await get_redis_async(),
            source=dispatch if restore else reservation,
            target=reservation if restore else dispatch,
            unless_exists=key,
        )

    async def release(self) -> bool:
        """Remove an unused reservation after refusal or refund."""
        return await hash_field_compare_and_delete(
            await get_redis_async(), RESERVATIONS, self.key, expected=self._record
        )


async def recover_reservations(
    refund: Callable[[Reservation, int], Awaitable[None]]
) -> None:
    redis = await get_redis_async()
    async for key, value in redis.hscan_iter(RESERVATIONS):
        try:
            record = as_str(value)
            if not record:
                continue
            item = Reservation.model_validate(
                JSONCryptor().decrypt(record.removeprefix("cancel:"))
            )
            if item.created + RESERVATION_TIMEOUT > time.time():
                continue
            # Fence a delayed worker before refunding. The wallet verifies the
            # original debit and deduplicates a retry after a lost acknowledgement.
            if not record.startswith("cancel:"):
                if not await hash_compare_and_set(
                    redis,
                    RESERVATIONS,
                    item.key,
                    expected=record,
                    new="cancel:" + record,
                ):
                    continue
            await refund(item, item.amount)
            await hash_field_compare_and_delete(
                redis,
                RESERVATIONS,
                item.key,
                expected=record if record.startswith("cancel:") else "cancel:" + record,
            )
        except Exception:
            logger.exception("Could not recover abandoned model reservation %s", key)
