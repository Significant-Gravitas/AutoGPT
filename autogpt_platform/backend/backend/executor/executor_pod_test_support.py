"""An executor pod for a test: a process of its own that runs a script with an executor
in it, beside a database service that it starts itself."""

import asyncio
import os
import random
import signal
import socket
import sys
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager, suppress

import httpx
import psutil

from backend.data.db_manager import DatabaseManager

POD_DEADLINE_SECONDS = 600
LAST_WORDS_SECONDS = 10
# How much of what a pod printed a failure shows, from its end.
SHOWN = 6000
# A call to the database service that isn't answered is made again at most a second
# later, for as long as the test waits for the pod.
_RPC_RETRY_ENV = {
    "PYRO_CLIENT_MAX_WAIT": "1",
    "PYRO_CLIENT_COMM_RETRY": "600",
    "RPC_CALL_DEADLINE_SECONDS": str(POD_DEADLINE_SECONDS),
}
# Below what Linux, macOS and Windows give to whoever asks for any port, and above the
# ports the test stack has. The service listens half a minute after its port was picked,
# and its own database engine asks for any port just before.
_PORTS = range(20_000, 32_000)


async def run_pod(
    script: str,
    entry: str,
    env: dict[str, str],
    *,
    talk: Callable[[asyncio.StreamWriter], Awaitable[None]] | None = None,
) -> tuple[int, str]:
    """Run *script* to its end with *entry* as the first line of its stdin, and return
    its exit code and what it printed. *talk* says more to it before stdin is closed.

    Whatever it started ends with it.

    Raises:
        AssertionError: it didn't end in time, or *talk* failed; with the last it
            printed.
    """
    pod = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env={
            **os.environ,
            **_RPC_RETRY_ENV,
            "DATABASE_API_PORT": str(free_port()),
            **env,
        },
        # A group of its own, which names what it started also when it has ended.
        start_new_session=True,
    )
    assert pod.stdin is not None and pod.stdout is not None
    printed = bytearray()
    # Read as it runs, or a full pipe would stall it.
    listening = asyncio.create_task(_listen(pod.stdout, printed))
    deadline = asyncio.timeout(POD_DEADLINE_SECONDS)
    try:
        async with deadline:
            # One that has ended already hears nothing, and its exit code says it.
            with suppress(ConnectionError):
                pod.stdin.write(entry.encode() + b"\n")
                await pod.stdin.drain()
            if talk is not None:
                await _talk_until_it_ends(pod, talk(pod.stdin))
            pod.stdin.close()
            code = await _exit_code(pod)
    except Exception as error:
        if isinstance(error, ConnectionError):
            # Nobody listens any more, so it is about to end and say why.
            with suppress(TimeoutError):
                await asyncio.wait_for(_exit_code(pod), LAST_WORDS_SECONDS)
        if deadline.expired():
            what = "The pod didn't end in time"
        elif pod.returncode is not None:
            what = f"The pod ended with exit code {pod.returncode} as the test talked to it"
        else:
            what = "Talking to the pod failed"
        said = printed.decode(errors="replace")[-SHOWN:]
        raise AssertionError(
            f"{what} ({type(error).__name__}). The last it printed:\n{said}"
        ) from error
    finally:
        # Neither it nor anything it started, as its database service, outlives the test.
        pod.stdin.close()
        _kill_with_what_it_started(pod.pid)
        # Nobody has its stdout open any more: all it printed is read, and its
        # transport closes.
        with suppress(TimeoutError):
            await asyncio.wait_for(
                asyncio.gather(listening, pod.wait()), LAST_WORDS_SECONDS
            )
    return code, printed.decode(errors="replace")


@contextmanager
def database_service() -> Iterator[None]:
    """For a pod's script: its own database service, which answers from here on.

    Raises:
        RuntimeError: it ended instead. What it printed says why.
    """
    with DatabaseManager() as service:
        url = f"http://{service.get_host()}:{service.get_port()}/health_check"
        while not _answers(url):
            if service.process is None or not service.process.is_alive():
                raise RuntimeError("The pod's database service ended as it started")
            time.sleep(0.2)
        yield


def free_port() -> int:
    for port in random.sample(_PORTS, len(_PORTS)):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"No port of {_PORTS} is free")


def _answers(url: str) -> bool:
    try:
        return httpx.get(url, timeout=5).is_success
    except httpx.HTTPError:
        return False


async def _exit_code(pod: asyncio.subprocess.Process) -> int:
    """`Process.wait` returns only once its stdout is closed too, which something it
    left behind can keep open."""
    while pod.returncode is None:
        await asyncio.sleep(0.05)
    return pod.returncode


async def _talk_until_it_ends(
    pod: asyncio.subprocess.Process, talk: Awaitable[None]
) -> None:
    talking = asyncio.ensure_future(talk)
    ended = asyncio.create_task(_exit_code(pod))
    try:
        await asyncio.wait({talking, ended}, return_when=asyncio.FIRST_COMPLETED)
        if talking.done():
            talking.result()
    finally:
        talking.cancel()
        ended.cancel()
        await asyncio.gather(talking, ended, return_exceptions=True)


async def _listen(stdout: asyncio.StreamReader, printed: bytearray) -> None:
    while said := await stdout.read(65_536):
        printed.extend(said)


def _kill_with_what_it_started(pid: int) -> None:
    """Also when the pod itself has ended: its group still names what it left behind.
    Windows has no such group, so there that only ends with a pod that still runs."""
    if sys.platform != "win32":
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, signal.SIGKILL)
        return
    try:
        root = psutil.Process(pid)
        # Collected before any kill: a killed parent's children are reparented
        # and no longer found under it.
        processes = [root, *root.children(recursive=True)]
    except psutil.NoSuchProcess:
        return
    for process in processes:
        with suppress(psutil.NoSuchProcess):
            process.kill()
