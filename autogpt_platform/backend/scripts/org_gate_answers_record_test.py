import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from scripts import org_gate_answers_record as recorder


def test_the_egress_guard_lets_through_only_the_services(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:secret@127.0.0.2:5432/db")
    monkeypatch.setenv("RABBITMQ_HOST", "127.0.0.3")
    reached = []

    def connect(_sock: socket.socket, address: tuple) -> None:
        reached.append(address[0])

    with patch.object(socket.socket, "connect", connect):
        with recorder._egress_to_services_only({"10.9.0.1", "10.9.0.2"}):
            for host in ("127.0.0.2", "127.0.0.3", "10.9.0.1", "10.9.0.2"):
                with socket.socket() as sock:
                    sock.connect((host, 1))
            with socket.socket() as sock, pytest.raises(ConnectionRefusedError):
                sock.connect(("10.9.0.3", 1))

    assert reached == ["127.0.0.2", "127.0.0.3", "10.9.0.1", "10.9.0.2"]


@pytest.mark.asyncio
async def test_the_redis_hosts_are_every_node_the_cluster_announces(monkeypatch):
    """The compose cluster announces each shard by its own name."""
    nodes = [SimpleNamespace(host=f"redis-{n}", port=17000 + n) for n in (0, 1, 2)]
    cluster = SimpleNamespace(get_nodes=lambda: nodes)
    monkeypatch.setattr(
        recorder.redis_client, "get_redis_async", AsyncMock(return_value=cluster)
    )
    monkeypatch.setattr(recorder.redis_client, "HOST", "redis-seed")

    assert await recorder._redis_hosts() == {
        "redis-seed",
        "redis-0",
        "redis-1",
        "redis-2",
    }
