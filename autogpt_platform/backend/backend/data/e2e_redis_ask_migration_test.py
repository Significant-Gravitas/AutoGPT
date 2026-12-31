"""Multi-shard ASK redirection regression test during active slot migration (#17090).

Spins up a private 3-shard ``redis:7`` cluster on disjoint host ports with
announced hostnames (mirroring CI and ``e2e_redis_restart_test.py``), places
one slot in active ``MIGRATING`` / ``IMPORTING`` state, warms 8 idle TCP
connections on the destination shard, and runs ``GET`` and ``SET NX`` through
``backend.data.redis_client.get_redis_async()``.

Gated on ``E2E_REDIS_CLUSTER_RESTART=1`` + ``docker`` on ``PATH``, which CI's
``data`` shard already enables (see ``.github/scripts/backend_test_shard.py``).
"""

from __future__ import annotations

import asyncio
import importlib
import os
import shutil
import socket
import subprocess
import time
from unittest.mock import patch
from uuid import uuid4

import pytest
from redis import Redis
from redis.asyncio.cluster import ClusterNode as AsyncClusterNode
from redis.backoff import NoBackoff
from redis.cluster import key_slot
from redis.exceptions import AskError
from redis.retry import Retry

import backend.data.redis_client as rc
from backend.data.redis_cluster import _AsyncClusterNode

# Disjoint from dev compose (17000-17002) and e2e_redis_restart_test (27110-27112).
ISOLATED_PROJECT = "redis-ask-migration-test"
ISOLATED_NETWORK = f"{ISOLATED_PROJECT}-net"
ISOLATED_PORTS = (27120, 27121, 27122)
ISOLATED_BUS_PORTS = (37120, 37121, 37122)
REDIS_IMAGE = "redis:7"
IDLE_CONNECTION_COUNT = 8


def _docker_available() -> bool:
    return shutil.which("docker") is not None


def _isolated_enabled() -> bool:
    return os.getenv("E2E_REDIS_CLUSTER_RESTART", "").lower() in ("1", "true", "yes")


ask_migration_only = pytest.mark.skipif(
    not (_docker_available() and _isolated_enabled()),
    reason=(
        "isolated docker cluster ASK migration e2e: "
        "requires docker + E2E_REDIS_CLUSTER_RESTART=1"
    ),
)


def _run(cmd: list[str], *, timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, check=False
    )


def _wait_port(port: int, *, deadline_s: float = 60.0) -> None:
    deadline = time.monotonic() + deadline_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return
        except OSError:
            time.sleep(0.5)
    raise TimeoutError(f"port {port} never opened within {deadline_s:.0f}s")


def _wait_cluster_ok(timeout_s: float = 60.0) -> None:
    """Wait for every master to converge, not just the seed's slot view."""
    deadline = time.monotonic() + timeout_s
    expected = {
        "cluster_state": "ok",
        "cluster_slots_assigned": "16384",
        "cluster_slots_ok": "16384",
        "cluster_slots_pfail": "0",
        "cluster_slots_fail": "0",
        "cluster_known_nodes": str(len(ISOLATED_PORTS)),
        "cluster_size": str(len(ISOLATED_PORTS)),
    }
    last_info: dict[int, str] = {}
    while time.monotonic() < deadline:
        ready = True
        for i, port in enumerate(ISOLATED_PORTS):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                ready = False
                break
            try:
                info = _run(
                    [
                        "docker",
                        "exec",
                        f"{ISOLATED_PROJECT}-redis-{i}",
                        "redis-cli",
                        "-p",
                        str(port),
                        "cluster",
                        "info",
                    ],
                    timeout=min(5.0, remaining),
                )
            except subprocess.TimeoutExpired:
                last_info[port] = "cluster info timed out"
                ready = False
                continue
            last_info[port] = info.stdout if info.returncode == 0 else info.stderr
            fields = dict(
                line.split(":", 1) for line in info.stdout.splitlines() if ":" in line
            )
            if info.returncode != 0 or any(
                fields.get(key) != value for key, value in expected.items()
            ):
                ready = False
        if ready:
            return
        time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))
    raise TimeoutError(f"isolated cluster never converged: {last_info}")


def _start_isolated_cluster() -> None:
    _run(["docker", "network", "create", ISOLATED_NETWORK])
    for i, (port, bus) in enumerate(zip(ISOLATED_PORTS, ISOLATED_BUS_PORTS)):
        name = f"{ISOLATED_PROJECT}-redis-{i}"
        _run(["docker", "rm", "-f", name])
        started = _run(
            [
                "docker",
                "run",
                "-d",
                "--name",
                name,
                "--network",
                ISOLATED_NETWORK,
                "--network-alias",
                f"redis-{i}",
                "-p",
                f"{port}:{port}",
                REDIS_IMAGE,
                "redis-server",
                "--port",
                str(port),
                "--cluster-enabled",
                "yes",
                "--cluster-config-file",
                "nodes.conf",
                "--cluster-node-timeout",
                "5000",
                "--cluster-require-full-coverage",
                "no",
                "--cluster-announce-hostname",
                f"redis-{i}",
                "--cluster-announce-port",
                str(port),
                "--cluster-announce-bus-port",
                str(bus),
                "--cluster-preferred-endpoint-type",
                "hostname",
            ]
        )
        if started.returncode != 0:
            raise RuntimeError(f"docker run redis-{i} failed: {started.stderr}")
    for port in ISOLATED_PORTS:
        _wait_port(port)
    created = _run(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            ISOLATED_NETWORK,
            REDIS_IMAGE,
            "redis-cli",
            "--cluster",
            "create",
            f"redis-0:{ISOLATED_PORTS[0]}",
            f"redis-1:{ISOLATED_PORTS[1]}",
            f"redis-2:{ISOLATED_PORTS[2]}",
            "--cluster-replicas",
            "0",
            "--cluster-yes",
        ]
    )
    if created.returncode != 0:
        raise RuntimeError(f"cluster create failed: {created.stderr}")
    _wait_cluster_ok()


def _teardown_isolated_cluster() -> None:
    for i in range(len(ISOLATED_PORTS)):
        _run(["docker", "rm", "-f", f"{ISOLATED_PROJECT}-redis-{i}"])
    _run(["docker", "network", "rm", ISOLATED_NETWORK])


@pytest.fixture(scope="module")
def isolated_ask_cluster():
    try:
        _start_isolated_cluster()
        yield
    finally:
        _teardown_isolated_cluster()


def _plain_redis(port: int) -> Redis:
    return Redis(
        host="127.0.0.1",
        port=port,
        decode_responses=True,
        socket_timeout=5,
        socket_connect_timeout=5,
        retry=Retry(NoBackoff(), 0),
    )


def _node_id(client: Redis) -> str:
    raw = client.execute_command("CLUSTER MYID")
    assert isinstance(raw, str) and raw
    return raw


def _find_owner_and_target(cluster: rc.RedisClient, key: str) -> tuple[int, int]:
    owner = cluster.get_node_from_key(key)
    assert owner is not None
    src_port = owner.port
    assert src_port in ISOLATED_PORTS, f"unexpected shard port: {src_port}"
    dst_port = next(port for port in ISOLATED_PORTS if port != src_port)
    return src_port, dst_port


def _prepare_migrating_slot(
    src: Redis,
    dst: Redis,
    *,
    slot: int,
    src_port: int,
    dst_port: int,
    existing_key: str,
    anchor_key: str,
) -> tuple[str, str]:
    src_id = _node_id(src)
    dst_id = _node_id(dst)
    src.set(existing_key, "before-migration")
    src.set(anchor_key, "stay-on-source")

    dst.execute_command("CLUSTER", "SETSLOT", slot, "IMPORTING", src_id)
    src.execute_command("CLUSTER", "SETSLOT", slot, "MIGRATING", dst_id)

    # Move existing_key while leaving anchor_key behind so the slot stays migrating.
    dst_idx = ISOLATED_PORTS.index(dst_port)
    migrated = src.execute_command(
        "MIGRATE",
        f"redis-{dst_idx}",
        dst_port,
        existing_key,
        0,
        5000,
    )
    assert (
        migrated == "OK"
    ), f"unexpected MIGRATE response from {src_port}: {migrated!r}"
    return src_id, dst_id


def _assert_source_replies_ask(src: Redis, key: str, slot: int, dst_port: int) -> None:
    with pytest.raises(AskError) as exc_info:
        src.get(key)
    assert exc_info.value.slot_id == slot
    assert exc_info.value.port == dst_port


async def _warm_idle_connections(node: _AsyncClusterNode, count: int) -> None:
    conns = [node.acquire_connection() for _ in range(count)]
    try:
        for conn in conns:
            await conn.send_command("PING")
            assert await conn.read_response() == "PONG"
    finally:
        for conn in conns:
            node.release(conn)
    assert len(node._free) >= count


@pytest.mark.asyncio
@pytest.mark.slow
@ask_migration_only
async def test_async_get_and_set_nx_succeed_during_slot_migration(
    isolated_ask_cluster, monkeypatch
) -> None:
    """GET and SET NX through get_redis_async() must succeed without TTL exhausted
    while a slot is actively migrating and the target holds 8 idle connections."""
    tag = f"ask-mig-{uuid4().hex[:8]}"
    existing_key = "{" + tag + "}:existing"
    new_key = "{" + tag + "}:new"
    anchor_key = "{" + tag + "}:anchor"
    slot = key_slot(existing_key.encode())
    assert key_slot(new_key.encode()) == slot

    cluster: rc.RedisClient | None = None
    src: Redis | None = None
    dst: Redis | None = None
    client: rc.AsyncRedisClient | None = None
    try:
        monkeypatch.setenv("REDIS_HOST", "127.0.0.1")
        monkeypatch.setenv("REDIS_PORT", str(ISOLATED_PORTS[0]))
        monkeypatch.setenv("REDIS_CLUSTER_HOST", "127.0.0.1")
        monkeypatch.setenv("REDIS_CLUSTER_PORT", str(ISOLATED_PORTS[0]))
        monkeypatch.setenv("REDIS_USE_ANNOUNCED_ADDRESS", "false")
        monkeypatch.delenv("REDIS_PASSWORD", raising=False)
        importlib.reload(rc)

        cluster = rc.get_redis()
        src_port, dst_port = _find_owner_and_target(cluster, existing_key)
        src = _plain_redis(src_port)
        dst = _plain_redis(dst_port)
        # Confirm all masters are healthy immediately before changing any slot.
        _wait_cluster_ok()
        _prepare_migrating_slot(
            src,
            dst,
            slot=slot,
            src_port=src_port,
            dst_port=dst_port,
            existing_key=existing_key,
            anchor_key=anchor_key,
        )
        _assert_source_replies_ask(src, existing_key, slot, dst_port)

        client = await rc.get_redis_async()
        target_node = client.get_node(host="127.0.0.1", port=dst_port)
        assert isinstance(target_node, _AsyncClusterNode)
        await _warm_idle_connections(target_node, IDLE_CONNECTION_COUNT)

        recorded_cmds: list[str] = []
        original_exec = AsyncClusterNode.execute_command

        async def _spy_exec(self: AsyncClusterNode, *args, **kwargs):
            if self is target_node and args:
                recorded_cmds.append(str(args[0]).upper())
            return await original_exec(self, *args, **kwargs)

        with patch.object(AsyncClusterNode, "execute_command", new=_spy_exec):
            got_existing = await asyncio.wait_for(
                client.get(existing_key), timeout=10.0
            )
            assert got_existing == "before-migration"

            created = await asyncio.wait_for(
                client.set(new_key, "created-during-migration", nx=True),
                timeout=10.0,
            )
            assert created is True

            got_new = await asyncio.wait_for(client.get(new_key), timeout=10.0)
            assert got_new == "created-during-migration"

            blocked = await asyncio.wait_for(
                client.set(existing_key, "should-not-overwrite", nx=True),
                timeout=10.0,
            )
            assert blocked is None
            assert await asyncio.wait_for(client.get(existing_key), timeout=10.0) == (
                "before-migration"
            )

        # Confirm the ASK redirection path actually ran and the slot stayed migrating.
        assert recorded_cmds.count("ASKING") >= 4
        _assert_source_replies_ask(src, existing_key, slot, dst_port)
    finally:
        try:
            for node in (src, dst):
                if node is not None:
                    try:
                        node.execute_command("CLUSTER", "SETSLOT", slot, "STABLE")
                    except Exception:
                        pass
                    try:
                        node.close()
                    except Exception:
                        pass
            try:
                if client is not None:
                    await rc.disconnect_async()
            finally:
                if cluster is not None:
                    try:
                        cluster.close()
                    except Exception:
                        pass
                    finally:
                        rc.get_redis.cache_clear()
        finally:
            monkeypatch.undo()
            importlib.reload(rc)
