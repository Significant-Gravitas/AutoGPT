"""Whether the refunds team was told a refund or dispute was processed.

`UserCredit.deduct_credits` runs again for a redelivered event, and a
chargeback's credits are already taken when it opens, so "this delivery wrote
the debit" can't say whether the notice went. The notice is marked here once
it went, so a failed send is sent again by the next delivery, and a stop
between the send and the mark can only repeat it. With Redis failing, it is
sent.
"""

import logging
from datetime import timedelta

from backend.data.redis_client import get_redis_async

logger = logging.getLogger(__name__)

NOTICE_KEY = "refund_notice:processed:{request_id}"
NOTICE_KEPT = timedelta(days=30)


async def notice_sent(request_id: str) -> bool:
    """Whether the processed notice for *request_id* (a refund or dispute)
    was sent."""
    try:
        redis = await get_redis_async()
        return bool(await redis.exists(NOTICE_KEY.format(request_id=request_id)))
    except Exception:
        logger.warning(
            f"Refund notice for {request_id}: not known if sent", exc_info=True
        )
        return False


async def remember_notice(request_id: str) -> None:
    """Mark the processed notice for *request_id* as sent."""
    try:
        redis = await get_redis_async()
        await redis.set(NOTICE_KEY.format(request_id=request_id), "1", ex=NOTICE_KEPT)
    except Exception:
        logger.warning(
            f"Refund notice for {request_id}: sent, not marked", exc_info=True
        )
