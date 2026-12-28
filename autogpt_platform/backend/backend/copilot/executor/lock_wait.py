"""Turns that find their chat locked wait on the broker until it is free.

A pod that is killed leaves its chats locked until the locks expire, while
RabbitMQ delivers its turns again at once. Another pod that drops such a turn
loses it, and the chat reads as running for hours. Requeueing it loses it too: a
quorum queue discards a message after 20 requeues, a fraction of a second here.

So the turn waits in a queue nothing consumes, and the broker returns it to the
run queue every ``LOCK_WAIT_SECONDS`` for whichever pod is there. However many
wait, they take no pod's delivery slots, and new messages still start. A turn
whose chat can't be locked because Redis is away waits here too.
"""

import logging
import time

from pika.adapters.blocking_connection import BlockingChannel
from pika.spec import BasicProperties

from backend.copilot import stream_registry
from backend.copilot.executor.utils import (
    COPILOT_CONSUMER_TIMEOUT_SECONDS,
    COPILOT_EXECUTION_EXCHANGE,
    COPILOT_LOCK_WAIT_ROUTING_KEY,
    LOCK_WAIT_SECONDS,
    CoPilotExecutionEntry,
)
from backend.data import redis_client as redis
from backend.data.redis_helpers import as_str

logger = logging.getLogger(__name__)

# A lock a live pod still holds after this isn't a turn's: none runs longer.
LONGEST_WAIT_SECONDS = COPILOT_CONSUMER_TIMEOUT_SECONDS
_WAITING_SINCE_HEADER = "x-waiting-since"


def wait_for_lock(
    channel: BlockingChannel,
    properties: BasicProperties,
    body: bytes,
    entry: CoPilotExecutionEntry,
) -> bool:
    """Have the broker deliver *entry* again a little later. The caller acks
    this delivery after it. False, and nothing sent, when the turn has ended or
    waited too long.

    Called on the channel's own thread, on a channel that confirms: it returns
    once the broker holds the message, and raises when it doesn't.
    """
    now = int(time.time())
    header = (properties.headers or {}).get(_WAITING_SINCE_HEADER)
    since = header if isinstance(header, int) else now
    # Without its id a turn's end can't be told, and it would run again after it.
    if not entry.turn_id or now - since >= LONGEST_WAIT_SECONDS:
        return False
    try:
        if turn_has_ended(entry.session_id, entry.turn_id):
            return False
        redis.get_redis().set(
            _waiting_key(entry.session_id), entry.turn_id, ex=LOCK_WAIT_SECONDS + 5
        )
    except Exception as e:
        logger.warning(f"Turn {entry.turn_id} waits without asking Redis: {e}")
    channel.basic_publish(
        exchange=COPILOT_EXECUTION_EXCHANGE.name,
        routing_key=COPILOT_LOCK_WAIT_ROUTING_KEY,
        body=body,
        properties=BasicProperties(
            delivery_mode=2, headers={_WAITING_SINCE_HEADER: since}
        ),
        mandatory=True,
    )
    return True


def turn_has_ended(session_id: str, turn_id: str) -> bool:
    """Whether the turn already ended, completed, failed or stopped, on any pod.

    ``mark_session_completed`` writes this record with the status that ends the
    turn, so a turn cut off in the middle has none and runs again.
    """
    if not turn_id:
        return False
    record = stream_registry.get_turn_terminal_key(session_id, turn_id)
    return bool(redis.get_redis().exists(record))


async def is_waiting_for_lock(session_id: str, turn_id: str) -> bool:
    """Whether the turn waits here, so that a Stop need not wait for a pod to
    confirm it: the one that ran the turn is gone, or lost its connection."""
    client = await redis.get_redis_async()
    return as_str(await client.get(_waiting_key(session_id))) == turn_id


def _waiting_key(session_id: str) -> str:
    return f"copilot:session:{session_id}:waiting"
