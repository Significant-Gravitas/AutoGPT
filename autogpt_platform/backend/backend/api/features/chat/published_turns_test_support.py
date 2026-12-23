"""What end-to-end tests of turns that start without a request share: a copy
of every turn published to Otto's executor, read from the test RabbitMQ as
the executor would read it."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import aio_pika

from backend.copilot.executor.utils import (
    COPILOT_EXECUTION_EXCHANGE,
    COPILOT_EXECUTION_ROUTING_KEY,
    CoPilotExecutionEntry,
    create_copilot_queue_config,
)
from backend.data.rabbitmq import AsyncRabbitMQ

# Far longer than a publish takes to arrive; only a turn that was never
# published waits this long.
ARRIVAL_DEADLINE_S = 30


@asynccontextmanager
async def published_turns() -> AsyncIterator[aio_pika.abc.AbstractQueue]:
    """A queue of the test's own that gets a copy of every turn published to
    Otto's executor from here on."""
    consumer = AsyncRabbitMQ(create_copilot_queue_config())
    await consumer.connect()
    try:
        channel = await consumer.get_channel()
        exchange = await channel.get_exchange(COPILOT_EXECUTION_EXCHANGE.name)
        copies = await channel.declare_queue(exclusive=True, auto_delete=True)
        await copies.bind(exchange, routing_key=COPILOT_EXECUTION_ROUTING_KEY)
        try:
            yield copies
        finally:
            await copies.delete(if_unused=False, if_empty=False)
    finally:
        await consumer.disconnect()


async def turn_published_for(
    copies: aio_pika.abc.AbstractQueue, session_id: str
) -> CoPilotExecutionEntry:
    """The next turn published for *session_id*, waiting for it to arrive."""
    async with asyncio.timeout(ARRIVAL_DEADLINE_S):
        while True:
            for entry in await turns_published(copies):
                if entry.session_id == session_id:
                    return entry
            await asyncio.sleep(0.1)


async def turns_published(
    copies: aio_pika.abc.AbstractQueue,
) -> list[CoPilotExecutionEntry]:
    """Every turn published so far, without waiting for more."""
    entries = []
    while (message := await copies.get(no_ack=True, fail=False)) is not None:
        entries.append(CoPilotExecutionEntry.model_validate_json(message.body))
    return entries
