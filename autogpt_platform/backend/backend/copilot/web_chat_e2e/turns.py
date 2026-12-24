"""The turns the app hands the copilot executor, read off RabbitMQ."""

import json
import uuid
from typing import Any

from backend.copilot.executor.utils import (
    COPILOT_EXECUTION_EXCHANGE,
    COPILOT_EXECUTION_QUEUE_NAME,
    COPILOT_EXECUTION_ROUTING_KEY,
    create_copilot_queue_config,
)
from backend.data.rabbitmq import AsyncRabbitMQ, Queue


class TurnTap:
    """Every turn the app hands the copilot executor, read from a queue of the
    sweep's own bound beside the executor's: publishing waits for the
    broker's confirmation, so a turn is here once its request has answered."""

    def __init__(self, client: AsyncRabbitMQ, name: str) -> None:
        self._client = client
        self._name = name

    @classmethod
    async def opened(cls) -> "TurnTap":
        name = f"web-chat-e2e-turns-{uuid.uuid4().hex}"
        # The executor's own exchange and queue, as the app declares them,
        # and the sweep's queue beside it.
        config = create_copilot_queue_config()
        config.queues.append(
            Queue(
                name=name,
                durable=False,
                exchange=COPILOT_EXECUTION_EXCHANGE,
                routing_key=COPILOT_EXECUTION_ROUTING_KEY,
                # Gone within minutes should the sweep die mid-run.
                arguments={"x-expires": 600_000},
            )
        )
        client = AsyncRabbitMQ(config)
        await client.connect()
        return cls(client, name)

    async def taken(self, chats: set[str]) -> list[dict[str, Any]]:
        """The turns handed over for ``chats`` since the last call, in order."""
        channel = await self._client.get_channel()
        queue = await channel.get_queue(self._name)
        turns = []
        while (message := await queue.get(no_ack=True, fail=False)) is not None:
            turn = json.loads(message.body)
            if turn["session_id"] in chats:
                turns.append(turn)
        return turns

    async def close(self, chats: set[str]) -> None:
        """Take this sweep's turns off the executor's queue, leaving any other
        turn where it was, and drop the sweep's own queue."""
        channel = await self._client.get_channel()
        run_queue = await channel.get_queue(COPILOT_EXECUTION_QUEUE_NAME)
        others = []
        while (message := await run_queue.get(no_ack=False, fail=False)) is not None:
            if json.loads(message.body).get("session_id") in chats:
                await message.ack()
            else:
                others.append(message)
        for message in others:
            await message.reject(requeue=True)
        await (await channel.get_queue(self._name)).delete(
            if_unused=False, if_empty=False
        )
        await self._client.disconnect()
