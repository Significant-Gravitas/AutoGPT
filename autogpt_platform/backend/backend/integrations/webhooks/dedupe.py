"""One run per event, however many times its provider delivers it.

A provider sends an event again when our answer is late or lost, and sometimes sends
one twice anyway. Without this each delivery starts, and charges for, another run.
"""

import asyncio
import hashlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import uuid4

from backend.data.redis_client import get_redis_async
from backend.data.redis_helpers import string_compare_and_set
from backend.executor.run_started import reporting_started_runs
from backend.util.url_redaction import mask_credential

logger = logging.getLogger(__name__)

# While the run is being queued. Brief, so that when a server stops halfway, the
# provider's next try can still start the run.
_STARTING_SECONDS = 2 * 60
# Once it is queued: longer than the three days Stripe retries for, and shorter than
# the week without updates after which Telegram may use an update's ID again.
_STARTED_SECONDS = 4 * 24 * 60 * 60


@asynccontextmanager
async def one_run_per_event(
    webhook_id: str, trigger_id: str, event_id: str | None
) -> AsyncIterator[bool]:
    """Yield whether this delivery may start the trigger's run: False if another
    delivery of the event has queued it, or is about to.

    A block that queues no run leaves the event to the next delivery. Without an
    `event_id` every delivery may start one.
    """
    if event_id is None:
        yield True
        return
    claim = _EventClaim(webhook_id, trigger_id, event_id)
    if not await claim.hold(_STARTING_SECONDS):
        logger.info(
            f"Skipping trigger #{trigger_id} for an event that webhook "
            f"#{mask_credential(webhook_id)} already delivered"
        )
        yield False
        return
    queued = False

    async def keep(_run_id: str) -> None:
        nonlocal queued
        queued = True
        # Shielded: cut off with its request, the event would be let go too soon.
        await asyncio.shield(claim.hold(_STARTED_SECONDS))

    try:
        with reporting_started_runs(keep):
            yield True
    finally:
        if not queued:
            await claim.release()


class _EventClaim:
    """One delivery's claim on an event, for one trigger."""

    def __init__(self, webhook_id: str, trigger_id: str, event_id: str):
        # Hashed: a webhook's ID is a credential, and an event's comes from outside.
        event = "\n".join((webhook_id, trigger_id, event_id))
        self._key = f"webhook_event:{hashlib.sha256(event.encode()).hexdigest()}"
        self._token = uuid4().hex

    async def hold(self, seconds: int) -> bool:
        """Hold the event for `seconds` from now, unless another delivery does.

        Also True when Redis can't answer: a rare second run beats none at all."""
        return await self._replace_own(self._token, seconds)

    async def release(self) -> None:
        await self._replace_own(None)

    async def _replace_own(self, new: str | None, seconds: int = 0) -> bool:
        try:
            return await string_compare_and_set(
                await get_redis_async(),
                self._key,
                expected=self._token,
                new=new,
                ttl_seconds=seconds,
                or_missing=new is not None,
            )
        except Exception:
            logger.warning("Webhook event claim failed; carrying on", exc_info=True)
            return True
