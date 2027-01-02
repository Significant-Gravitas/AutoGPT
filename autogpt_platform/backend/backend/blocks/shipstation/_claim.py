"""Keeps two runs from buying a label for one shipment at the same moment.

ShipStation has no idempotency keys, and a new label can take a while to show in
its list, so a run claims the shipment before it checks and buys.
"""

import logging
from asyncio import timeout

from redis.exceptions import RedisClusterException, RedisError

from backend.data.redis_client import get_redis_async
from backend.util.request import HTTPServerError

logger = logging.getLogger(__name__)

# Longer than the checks and the purchase can take with every retry. A purchase
# that got no clear answer stays claimed for as long, so nobody repeats it blind.
HOLD_SECONDS = 1800
# After a purchase, time for the label to show in ShipStation's list.
SETTLE_SECONDS = 120
_REDIS_SECONDS = 5
_REDIS_DOWN = (RedisError, RedisClusterException, OSError, TimeoutError)


class PurchaseClaim:
    def __init__(self, key: str):
        self._key = key

    async def release(self) -> None:
        """Nothing was bought, so another run may try."""
        await self._shorten_to(0)

    async def settle(self) -> None:
        """The label is bought; the shipment's own labels take over soon."""
        await self._shorten_to(SETTLE_SECONDS)

    async def _shorten_to(self, seconds: int) -> None:
        try:
            async with timeout(_REDIS_SECONDS):
                redis = await get_redis_async()
                await redis.expire(self._key, seconds)
        except _REDIS_DOWN as e:
            # It ends by itself, and the purchase's own result matters more.
            logger.warning(f"ShipStation label claim not shortened: {type(e).__name__}")


async def claim_purchase(shipment_id: str, is_test: bool) -> PurchaseClaim:
    """Without the claim nothing is bought, since a label costs money.

    It is on the shipment, not the connection, so it holds for everyone connected
    to the account and for a new key. The caller first makes sure that the
    shipment is in its own account."""
    kind = "test" if is_test else "live"
    key = f"shipstation:label_purchase:{kind}:{shipment_id}"
    try:
        async with timeout(_REDIS_SECONDS):
            redis = await get_redis_async()
            claimed = await redis.set(key, "1", nx=True, ex=HOLD_SECONDS)
    except _REDIS_DOWN as e:
        logger.warning(f"ShipStation label claim failed: {type(e).__name__}")
        raise HTTPServerError(
            "Could not make sure that no other run is buying this label, so nothing "
            "was bought. Try again in a few minutes.",
            503,
        ) from None
    if not claimed:
        raise ValueError(
            "Another run is buying a label for this shipment, or bought or tried to "
            "buy one a short while ago. This one bought nothing. If you just voided "
            f"a label to replace it, wait {SETTLE_SECONDS // 60} minutes, or "
            f"{HOLD_SECONDS // 60} minutes after a purchase that gave no clear answer. If not, "
            "look at the shipment's labels with List ShipStation Labels before trying "
            "again."
        )
    return PurchaseClaim(key)
