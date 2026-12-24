"""Workflow runs that spend, for the end-to-end tests of what an automatic
top-up during a run charges.

- `DatabaseManagerServer`: the database manager as deployed, in a process of
  its own. It debits the wallet and tops it up, so a test can run two and kill
  one.
- `Executor`: a process that charges a run's steps as the executor does, over
  the network to one of those servers.

Run as a program, this file is either of them."""

import asyncio
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import httpx

from backend.api.features.billing.credits import auto_top_up_lock
from backend.api.features.billing.credits.auto_top_up_charges_e2e_test_support import (
    BACKEND,
    START_SECONDS,
    STRIPE_KEY,
    Person,
)
from backend.api.features.billing.credits.fake_stripe_test_support import (
    HANG_SECONDS,
    FakeStripe,
)
from backend.app import run_processes
from backend.blocks.baas.bots import BaasBotJoinMeetingBlock
from backend.data import credit, stripe_client
from backend.data.db_manager import DatabaseManager
from backend.data.execution import ExecutionContext, NodeExecutionEntry
from backend.data.model import AutoTopUpConfig
from backend.data.redis_client import get_redis_async
from backend.executor.billing import charge_usage

_READY = "executor ready"
_CHARGED = "step charged: "


class _Process:
    def __init__(self, command: list[str], env: dict[str, str], log: Path) -> None:
        self._log = log
        with log.open("wb") as output:
            self._process = subprocess.Popen(
                [sys.executable, *command],
                cwd=BACKEND,
                env={**os.environ, "ENABLE_CREDIT": "true", **env},
                stdin=subprocess.PIPE,
                stdout=output,
                stderr=subprocess.STDOUT,
            )

    def kill(self) -> None:
        """Gone at once, as when its machine is lost: nothing is cleaned up."""
        self._process.send_signal(signal.SIGKILL)
        self._process.wait(timeout=30)

    def stop(self) -> None:
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.kill()

    def _lives(self) -> bool:
        return self._process.poll() is None

    def _said(self) -> str:
        return self._log.read_text(errors="replace")


class DatabaseManagerServer(_Process):
    """*lock_seconds*: how long a user's lock outlives this server when it is
    killed, which a test then has to wait for."""

    def __init__(
        self, stripe: FakeStripe, log: Path, lock_seconds: float | None = None
    ) -> None:
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            self.port = free.getsockname()[1]
        super().__init__(
            ["-m", __name__, "database-manager", str(lock_seconds or "")],
            {
                "DATABASE_API_PORT": str(self.port),
                "STRIPE_API_KEY": STRIPE_KEY,
                "STRIPE_API_BASE": stripe.url,
            },
            log,
        )

    async def ready(self) -> None:
        deadline = time.monotonic() + START_SECONDS
        url = f"http://127.0.0.1:{self.port}/health_check"
        async with httpx.AsyncClient(timeout=5) as client:
            while time.monotonic() < deadline and self._lives():
                try:
                    if (await client.get(url)).status_code == 200:
                        return
                except httpx.TransportError:
                    pass
                await asyncio.sleep(0.2)
        raise RuntimeError(f"No database manager:\n{self._said()[-4000:]}")


class Executor(_Process):
    """It charges one step at a time; two runs side by side need two."""

    def __init__(self, server: DatabaseManagerServer, log: Path) -> None:
        super().__init__(
            ["-m", __name__, "executor"], {"DATABASE_API_PORT": str(server.port)}, log
        )
        self._asked = 0

    async def ready(self) -> None:
        await self._until(lambda said: _READY in said, START_SECONDS)

    async def step(self, run: "Run", within: float) -> int:
        """Charge the next step of *run*, as before the step is carried out.
        What it cost, once the executor would carry it out."""
        assert self._process.stdin
        self._asked += 1
        self._process.stdin.write(run.next_step().model_dump_json().encode() + b"\n")
        self._process.stdin.flush()
        await self._until(lambda said: said.count(_CHARGED) >= self._asked, within)
        return int(self._said().split(_CHARGED)[self._asked].split()[0])

    async def _until(self, done, within: float) -> None:
        deadline = time.monotonic() + within
        while not done(self._said()):
            if time.monotonic() > deadline or not self._lives():
                raise RuntimeError(f"The executor stopped:\n{self._said()[-4000:]}")
            await asyncio.sleep(0.05)


class Run:
    """One run of a workflow by *person*, billed to *org* if it is given."""

    def __init__(self, person: Person, org: str | None = None, own: bool = False):
        self.id = str(uuid4())
        self._person = person
        self._graph = str(uuid4())
        self._context = ExecutionContext(organization_id=org, bills_own_wallet=own)

    def next_step(self) -> NodeExecutionEntry:
        return NodeExecutionEntry(
            user_id=self._person.id,
            graph_exec_id=self.id,
            graph_id=self._graph,
            graph_version=1,
            node_exec_id=str(uuid4()),
            node_id=str(uuid4()),
            block_id=BaasBotJoinMeetingBlock().id,
            inputs={},
            execution_context=self._context,
        )


def _charge_steps() -> None:
    print(_READY, flush=True)
    for line in sys.stdin:
        cost, _, _ = charge_usage(NodeExecutionEntry.model_validate_json(line), 0)
        print(f"{_CHARGED}{cost}", flush=True)


@asynccontextmanager
async def stopped_after_a_debit(person: Person) -> AsyncIterator[None]:
    """What *person* spends meanwhile is debited and gets no further: their
    database manager stops before it looks at whether to top them up."""
    redis = await get_redis_async()
    await redis.set(_stop_sign(person.id), "1", ex=int(HANG_SECONDS))
    try:
        yield
    finally:
        await redis.delete(_stop_sign(person.id))


def _stop_sign(user_id: str) -> str:
    return f"test:stopped-after-a-debit:{user_id}"


def _stopping_after_a_debit(
    read_settings: Callable[[str], Awaitable[AutoTopUpConfig]],
) -> Callable[[str], Awaitable[AutoTopUpConfig]]:
    """The first thing a server reads once a debit is made."""

    async def read(user_id: str) -> AutoTopUpConfig:
        redis = await get_redis_async()
        while await redis.exists(_stop_sign(user_id)):
            await asyncio.sleep(0.05)
        return await read_settings(user_id)

    return read


def _serve_the_database() -> None:
    # Tests hold a charge's answer for as long as they need. How long the
    # platform waits for one is no part of what they check, so here it waits
    # for as long as the Stripe library lets it.
    stripe_client.DEFAULT_TIMEOUT_SECONDS = HANG_SECONDS
    credit.get_auto_top_up = _stopping_after_a_debit(credit.get_auto_top_up)
    if lock_seconds := sys.argv[2]:
        auto_top_up_lock._LOCK_TTL_SECONDS = float(lock_seconds)
        auto_top_up_lock._LOCK_RENEW_EVERY_SECONDS = float(lock_seconds) / 4
    run_processes(DatabaseManager())


if __name__ == "__main__":
    {"executor": _charge_steps, "database-manager": _serve_the_database}[sys.argv[1]]()
