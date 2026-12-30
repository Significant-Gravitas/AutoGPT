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
from backend.util.dropped_cancel import raise_a_dropped_cancel
from backend.util.url_redaction import mask_credential

logger = logging.getLogger(__name__)

# Renewed until the run is queued, which can take many minutes when the queue is down.
# Brief, so that a server that stops halfway soon lets go of the event.
_STARTING_SECONDS = 2 * 60
_RENEW_EVERY_SECONDS = _STARTING_SECONDS / 3
# Once it is queued: longer than the three days Stripe retries for, and shorter than
# the week without updates after which Telegram may use an update's ID again.
_STARTED_SECONDS = 4 * 24 * 60 * 60
# What the event's key holds from then on, in place of a delivery's token.
_STARTED = "started"


class EventStillStarting(Exception):
    """Another delivery of the event is starting its run, which can still fail."""


@asynccontextmanager
async def one_run_per_event(
    webhook_id: str, trigger_id: str, event_id: str | None
) -> AsyncIterator[bool]:
    """Yield whether this delivery may start the trigger's run: False once another
    delivery of the event has queued it.

    Raises `EventStillStarting` while another one is about to. The provider must then
    send the event again, in case that one fails. A block that queues no run leaves the
    event to the next delivery. Without an `event_id` every delivery may start one.
    """
    if event_id is None:
        yield True
        return
    claim = _EventClaim(webhook_id, trigger_id, event_id)
    try:
        if not await claim.take():
            if not await claim.has_started():
                raise EventStillStarting(f"Trigger #{trigger_id} is being started")
            logger.info(
                f"Skipping trigger #{trigger_id} for an event that webhook "
                f"#{mask_credential(webhook_id)} already delivered"
            )
            yield False
            return
        with reporting_started_runs(claim.record_start):
            yield True
    finally:
        # Also when cut off while taking the claim, which Redis may have stored by then.
        await claim.release()


class _EventClaim:
    """One delivery's claim on an event, for one trigger."""

    def __init__(self, webhook_id: str, trigger_id: str, event_id: str):
        # Hashed: a webhook's ID is a credential, and an event's comes from outside.
        event = "\n".join((webhook_id, trigger_id, event_id))
        self._key = f"webhook_event:{hashlib.sha256(event.encode()).hexdigest()}"
        self._token = uuid4().hex
        self._renewal: asyncio.Task[None] | None = None
        self._started = False

    async def take(self) -> bool:
        """Claim the event, unless another delivery has, and keep the claim renewed.

        Also True when Redis can't answer: a rare second run beats none at all."""
        if not await self._replace_own(self._token, _STARTING_SECONDS, or_missing=True):
            return False
        self._renewal = asyncio.create_task(self._keep_renewed())
        return True

    async def record_start(self, _run_id: str) -> None:
        """Hold the event for as long as its provider may send it again."""
        self._started = True
        # Shielded: cut off with its request, the event would be let go too soon.
        await asyncio.shield(self._hold())

    async def release(self) -> None:
        """Leave the event to the next delivery, unless its run is queued."""
        if not self._started:
            self._stop_renewing()
            await self._replace_own(None)

    async def has_started(self) -> bool:
        """Whether a run of the event is queued. False when Redis can't answer: the
        event then comes again, which is safe either way."""
        try:
            redis = await get_redis_async()
            return await redis.get(self._key) == _STARTED
        except Exception:
            logger.warning("Webhook event claim can't be read", exc_info=True)
            return False

    async def _keep_renewed(self) -> None:
        while True:
            raise_a_dropped_cancel()
            await asyncio.sleep(_RENEW_EVERY_SECONDS)
            if not await self._replace_own(self._token, _STARTING_SECONDS):
                return  # The run is queued, or the claim ran out after all.

    def _stop_renewing(self) -> None:
        if self._renewal is not None:
            self._renewal.cancel()

    async def _hold(self) -> None:
        await self._replace_own(_STARTED, _STARTED_SECONDS, or_missing=True)
        # Not before: when Redis is slow, that can take longer than a claim lasts.
        self._stop_renewing()

    async def _replace_own(
        self, new: str | None, seconds: int = 0, or_missing: bool = False
    ) -> bool:
        try:
            return await string_compare_and_set(
                await get_redis_async(),
                self._key,
                expected=self._token,
                new=new,
                ttl_seconds=seconds,
                or_missing=or_missing,
            )
        except Exception:
            logger.warning("Webhook event claim failed; carrying on", exc_info=True)
            return True
