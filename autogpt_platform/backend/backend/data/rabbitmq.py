import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from enum import Enum
from typing import Awaitable, Optional
from uuid import uuid4

import aio_pika
import pika
import pika.adapters.blocking_connection
from pika.spec import BasicProperties
from pydantic import BaseModel

from backend.util.retry import conn_retry, func_retry
from backend.util.settings import Settings

logger = logging.getLogger(__name__)

# RabbitMQ Connection Constants
# These constants solve specific connection stability issues observed in production

# BLOCKED_CONNECTION_TIMEOUT (300s = 5 minutes)
# Problem: Connection can hang indefinitely if RabbitMQ server is overloaded
# Solution: Timeout and reconnect if connection is blocked for too long
# Use case: Network issues or server resource constraints
BLOCKED_CONNECTION_TIMEOUT = 300

# SOCKET_TIMEOUT (30s)
# Problem: Network operations can hang indefinitely on poor connections
# Solution: Fail fast on socket operations to enable quick reconnection
# Use case: Network latency, packet loss, or connectivity issues
SOCKET_TIMEOUT = 30

# CONNECTION_ATTEMPTS (5 attempts)
# Problem: Temporary network issues cause permanent connection failures
# Solution: More retry attempts for better resilience during long executions
# Use case: Transient network issues during service startup or long-running operations
CONNECTION_ATTEMPTS = 5

# RETRY_DELAY (1 second)
# Problem: Immediate reconnection attempts can overwhelm the server
# Solution: Quick retry for faster recovery while still being respectful
# Use case: Faster reconnection for long-running executions that need to resume quickly
RETRY_DELAY = 1

# LOOP_SHUTDOWN_CLOSE_TIMEOUT (5s)
# Problem: Closing a connection can wait on a socket that has stopped draining
# Solution: Give up after this long rather than hold up the loop's shutdown
# Use case: Closing a connection when its event loop shuts down (_close_with_loop)
LOOP_SHUTDOWN_CLOSE_TIMEOUT = 5


class ExchangeType(str, Enum):
    DIRECT = "direct"
    FANOUT = "fanout"
    TOPIC = "topic"
    HEADERS = "headers"


class Exchange(BaseModel):
    name: str
    type: ExchangeType
    durable: bool = True
    auto_delete: bool = False


class Queue(BaseModel):
    name: str
    durable: bool = True
    auto_delete: bool = False
    # Optional exchange binding configuration
    exchange: Optional[Exchange] = None
    routing_key: Optional[str] = None
    arguments: Optional[dict] = None


class RabbitMQConfig(BaseModel):
    """Configuration for a RabbitMQ service instance"""

    vhost: str = "/"
    exchanges: list[Exchange]
    queues: list[Queue]


def declare_broadcast_queue(
    channel: "pika.adapters.blocking_connection.BlockingChannel",
    exchange: Exchange,
    instance_id: str,
) -> str:
    """Give this process its own queue on a fanout exchange, and return its name.

    A fanout reaches every process only when every process owns a queue:
    consumers sharing one queue are round-robined, so a broadcast lands on one
    arbitrary instance. Exclusive and auto-delete, so the queue dies with the
    connection that declared it — which is why callers re-declare on reconnect.
    """
    queue_name = f"{exchange.name}.instance.{instance_id}.{uuid4().hex[:8]}"
    channel.queue_declare(
        queue=queue_name, durable=False, exclusive=True, auto_delete=True
    )
    channel.queue_bind(queue=queue_name, exchange=exchange.name, routing_key="")
    return queue_name


# Only waits for the last old-image instance to drain, which is a rollout-scale
# event; costs one passive declare per instance per interval.
SHARED_QUEUE_REAP_INTERVAL_SECONDS = 5 * 60


def start_shared_queue_reaper(
    channel: "pika.adapters.blocking_connection.BlockingChannel", queue_name: str
) -> None:
    """Delete a retired fleet-wide queue once no instance is draining it.

    Runs now and every few minutes after, on the consumer's own connection:
    a pika ``BlockingConnection`` is not thread-safe, and ``call_later`` fires
    from inside ``start_consuming``. An old-image instance that reconnects
    declares that queue again, so the pass repeats while this consumer lives.
    """
    reap_shared_queue(channel, queue_name)
    try:
        channel.connection.call_later(
            SHARED_QUEUE_REAP_INTERVAL_SECONDS,
            lambda: start_shared_queue_reaper(channel, queue_name),
        )
    except Exception as e:
        logger.debug(f"{queue_name} reaper not re-armed: {e}")


def reap_shared_queue(
    channel: "pika.adapters.blocking_connection.BlockingChannel", queue_name: str
) -> bool:
    """Delete the shared queue if it exists and nothing consumes it.

    The consumer count is the rollout gate: while an old-image instance is
    still draining that queue, deleting it would take its broadcasts away.
    Runs on a scratch channel because a 404 from the passive declare closes
    the channel it arrives on, and the caller's is carrying the consumer.
    """
    try:
        scratch = channel.connection.channel()
    except Exception:
        logger.warning(f"Could not open a channel to reap {queue_name}")
        return False
    try:
        queue = scratch.queue_declare(queue=queue_name, passive=True).method
        if queue.consumer_count:
            return False
        # Check-then-act, because RabbitMQ refuses `if_unused` on a quorum queue:
        # an instance that re-consumes in the gap re-declares it on reconnect.
        scratch.queue_delete(queue=queue_name)
        logger.info(f"Deleted retired queue {queue_name}")
        return True
    except Exception as e:
        logger.debug(f"{queue_name} not reaped: {e}")
        return False
    finally:
        if scratch.is_open:
            scratch.close()


class RabbitMQBase(ABC):
    """Base class for RabbitMQ connections with shared configuration"""

    def __init__(self, config: RabbitMQConfig):
        settings = Settings()
        self.host = settings.config.rabbitmq_host
        self.port = settings.config.rabbitmq_port
        self.username = settings.secrets.rabbitmq_default_user
        self.password = settings.secrets.rabbitmq_default_pass
        self.config = config

        self._connection = None
        self._channel = None

    @property
    def is_connected(self) -> bool:
        """Check if we have a valid connection"""
        return bool(self._connection)

    @property
    def is_ready(self) -> bool:
        """Check if we have a valid channel"""
        return bool(self.is_connected and self._channel)

    @abstractmethod
    def connect(self) -> None | Awaitable[None]:
        """Establish connection to RabbitMQ"""
        pass

    @abstractmethod
    def disconnect(self) -> None | Awaitable[None]:
        """Close connection to RabbitMQ"""
        pass

    @abstractmethod
    def declare_infrastructure(self) -> None | Awaitable[None]:
        """Declare exchanges and queues for this service"""
        pass


class SyncRabbitMQ(RabbitMQBase):
    """Synchronous RabbitMQ client"""

    @property
    def is_connected(self) -> bool:
        return bool(self._connection and self._connection.is_open)

    @property
    def is_ready(self) -> bool:
        return bool(self.is_connected and self._channel and self._channel.is_open)

    @conn_retry("RabbitMQ", "Acquiring connection")
    def connect(self) -> None:
        if self.is_connected:
            return

        credentials = pika.PlainCredentials(self.username, self.password)
        parameters = pika.ConnectionParameters(
            host=self.host,
            port=self.port,
            virtual_host=self.config.vhost,
            credentials=credentials,
            blocked_connection_timeout=BLOCKED_CONNECTION_TIMEOUT,
            socket_timeout=SOCKET_TIMEOUT,
            connection_attempts=CONNECTION_ATTEMPTS,
            retry_delay=RETRY_DELAY,
            heartbeat=300,  # 5 minute timeout (heartbeats sent every 2.5 min)
        )

        self._connection = pika.BlockingConnection(parameters)
        self._channel = self._connection.channel()
        self._channel.basic_qos(prefetch_count=1)

        self.declare_infrastructure()

    def disconnect(self) -> None:
        if self._channel:
            if self._channel.is_open:
                self._channel.close()
            self._channel = None
        if self._connection:
            if self._connection.is_open:
                self._connection.close()
            self._connection = None

    def declare_infrastructure(self) -> None:
        """Declare exchanges and queues for this service"""
        if not self.is_ready:
            self.connect()

        if self._channel is None:
            raise RuntimeError("Channel should be established after connect")

        # Declare exchanges
        for exchange in self.config.exchanges:
            self._channel.exchange_declare(
                exchange=exchange.name,
                exchange_type=exchange.type.value,
                durable=exchange.durable,
                auto_delete=exchange.auto_delete,
            )

        # Declare queues and bind them to exchanges
        for queue in self.config.queues:
            self._channel.queue_declare(
                queue=queue.name,
                durable=queue.durable,
                auto_delete=queue.auto_delete,
                arguments=queue.arguments,
            )
            if queue.exchange:
                self._channel.queue_bind(
                    queue=queue.name,
                    exchange=queue.exchange.name,
                    routing_key=queue.routing_key or queue.name,
                )

    @func_retry
    def publish_message(
        self,
        routing_key: str,
        message: str,
        exchange: Optional[Exchange] = None,
        properties: Optional[BasicProperties] = None,
        mandatory: bool = True,
    ) -> None:
        if not self.is_ready:
            self.connect()

        if self._channel is None:
            raise RuntimeError("Channel should be established after connect")

        self._channel.basic_publish(
            exchange=exchange.name if exchange else "",
            routing_key=routing_key,
            body=message.encode(),
            properties=properties or BasicProperties(delivery_mode=2),
            mandatory=mandatory,
        )

    def get_channel(self) -> pika.adapters.blocking_connection.BlockingChannel:
        if not self.is_ready:
            self.connect()
        if self._channel is None:
            raise RuntimeError("Channel should be established after connect")
        return self._channel


class AsyncRabbitMQ(RabbitMQBase):
    """Asynchronous RabbitMQ client"""

    def __init__(self, config: RabbitMQConfig):
        super().__init__(config)
        self._reconnect_lock: asyncio.Lock | None = None
        self._loop_closer: AsyncGenerator[None, None] | None = None

    @property
    def is_connected(self) -> bool:
        return bool(self._connection and not self._connection.is_closed)

    @property
    def is_ready(self) -> bool:
        return bool(self.is_connected and self._channel and not self._channel.is_closed)

    @conn_retry("AsyncRabbitMQ", "Acquiring async connection")
    async def connect(self):
        if self.is_connected and self._channel and not self._channel.is_closed:
            return

        if (
            self.is_connected
            and self._connection
            and (self._channel is None or self._channel.is_closed)
        ):
            self._channel = await self._connection.channel()
            await self._channel.set_qos(prefetch_count=1)
            await self.declare_infrastructure()
            return

        self._connection = await aio_pika.connect_robust(
            host=self.host,
            port=self.port,
            login=self.username,
            password=self.password,
            virtualhost=self.config.vhost.lstrip("/"),
            blocked_connection_timeout=BLOCKED_CONNECTION_TIMEOUT,
            heartbeat=300,  # 5 minute timeout (heartbeats sent every 2.5 min)
        )
        self._loop_closer = await _close_with_loop(self._connection)
        self._channel = await self._connection.channel()
        await self._channel.set_qos(prefetch_count=1)

        await self.declare_infrastructure()

    async def disconnect(self):
        if self._channel:
            await self._channel.close()
            self._channel = None
        if self._connection:
            await self._connection.close()
            self._connection = None
        if self._loop_closer:
            await _stop_closing_with_loop(self._loop_closer)
            self._loop_closer = None

    async def declare_infrastructure(self):
        """Declare exchanges and queues for this service"""
        if not self.is_ready:
            await self.connect()

        if self._channel is None:
            raise RuntimeError("Channel should be established after connect")

        # Declare exchanges
        for exchange in self.config.exchanges:
            await self._channel.declare_exchange(
                name=exchange.name,
                type=exchange.type.value,
                durable=exchange.durable,
                auto_delete=exchange.auto_delete,
            )

        # Declare queues and bind them to exchanges
        for queue in self.config.queues:
            queue_obj = await self._channel.declare_queue(
                name=queue.name,
                durable=queue.durable,
                auto_delete=queue.auto_delete,
                arguments=queue.arguments,
            )
            if queue.exchange:
                exchange = await self._channel.get_exchange(queue.exchange.name)
                await queue_obj.bind(
                    exchange, routing_key=queue.routing_key or queue.name
                )

    @property
    def _lock(self) -> asyncio.Lock:
        if self._reconnect_lock is None:
            self._reconnect_lock = asyncio.Lock()
        return self._reconnect_lock

    async def _ensure_channel(self) -> aio_pika.abc.AbstractChannel:
        """Get a valid channel, reconnecting if the current one is stale.

        Uses a lock to prevent concurrent reconnection attempts from racing.
        """
        if self.is_ready:
            return self._channel  # type: ignore  # is_ready guarantees non-None

        async with self._lock:
            # Double-check after acquiring lock
            if self.is_ready:
                return self._channel  # type: ignore

            self._channel = None
            await self.connect()

            if self._channel is None:
                raise RuntimeError("Channel should be established after connect")

            return self._channel

    async def _publish_once(
        self,
        routing_key: str,
        message: str,
        exchange: Optional[Exchange] = None,
        persistent: bool = True,
    ) -> None:
        channel = await self._ensure_channel()

        if exchange:
            exchange_obj = await channel.get_exchange(exchange.name)
        else:
            exchange_obj = channel.default_exchange

        await exchange_obj.publish(
            aio_pika.Message(
                body=message.encode(),
                delivery_mode=(
                    aio_pika.DeliveryMode.PERSISTENT
                    if persistent
                    else aio_pika.DeliveryMode.NOT_PERSISTENT
                ),
            ),
            routing_key=routing_key,
        )

    @func_retry
    async def publish_message(
        self,
        routing_key: str,
        message: str,
        exchange: Optional[Exchange] = None,
        persistent: bool = True,
    ) -> None:
        try:
            await self._publish_once(routing_key, message, exchange, persistent)
        except aio_pika.exceptions.ChannelInvalidStateError:
            logger.warning(
                "RabbitMQ channel invalid, forcing reconnect and retrying publish"
            )
            async with self._lock:
                self._channel = None
            await self._publish_once(routing_key, message, exchange, persistent)

    async def get_channel(self) -> aio_pika.abc.AbstractChannel:
        return await self._ensure_channel()


_LOOP_CLOSERS_ATTR = "_rabbitmq_connection_closers"


async def _close_with_loop(
    connection: aio_pika.abc.AbstractRobustConnection,
) -> AsyncGenerator[None, None]:
    """Close ``connection`` when its event loop shuts down its async generators.

    A publisher cached by ``backend.util.clients`` lives as long as its
    process, so nothing else closes its connection. Still open when the loop
    closes, the connection's tasks are left pending, and destroying them at
    exit prints "Event loop is closed" tracebacks, which Error Reporting files
    as new errors. ``asyncio.run`` and every service's shared loop
    (``BaseAppService._run_shared_event_loop``) shut the generators down
    before closing; a loop that is only stopped keeps the connection open.
    """
    closer = _close_on_loop_shutdown(connection)
    await anext(closer)
    # Kept on the loop, as `backend.util.cache_redis` keeps its client's
    # finalizer: the loop holds the generators started on it only weakly,
    # and this way nothing here keeps a loop alive.
    loop = asyncio.get_running_loop()
    closers: list[AsyncGenerator[None, None]] = getattr(loop, _LOOP_CLOSERS_ATTR, [])
    closers.append(closer)
    setattr(loop, _LOOP_CLOSERS_ATTR, closers)
    return closer


async def _stop_closing_with_loop(closer: AsyncGenerator[None, None]) -> None:
    """Retire the closer of a connection the client has closed itself, so the
    loop does not keep the closed connection until it shuts down."""
    closers: list[AsyncGenerator[None, None]] = getattr(
        asyncio.get_running_loop(), _LOOP_CLOSERS_ATTR, []
    )
    if closer in closers:
        closers.remove(closer)
    await closer.aclose()


async def _close_on_loop_shutdown(
    connection: aio_pika.abc.AbstractRobustConnection,
) -> AsyncGenerator[None, None]:
    try:
        yield
    finally:
        if not connection.is_closed:
            try:
                async with asyncio.timeout(LOOP_SHUTDOWN_CLOSE_TIMEOUT):
                    await connection.close()
            except Exception as e:
                logger.warning(
                    f"Could not close a RabbitMQ connection at loop shutdown: {e!r}"
                )
