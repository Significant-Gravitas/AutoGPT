"""A pod of a test that can't do its work ends at once and says why, instead of keeping
its test waiting."""

import asyncio
import socket
import sys
import textwrap
from contextlib import suppress

import psutil
import pytest

from backend.executor import executor_pod_test_support as pods

ASKS_ITS_DATABASE_SERVICE = textwrap.dedent(
    """
    from backend.executor.executor_pod_test_support import database_service

    with database_service():
        print("it answers", flush=True)
    """
)


@pytest.mark.asyncio
async def test_a_pod_goes_on_once_its_database_service_answers() -> None:
    code, printed = await pods.run_pod(ASKS_ITS_DATABASE_SERVICE, "", {})

    assert code == 0, printed[-pods.SHOWN :]
    assert "it answers" in printed


@pytest.mark.asyncio
async def test_a_pod_whose_database_service_cannot_start_ends_and_says_so() -> None:
    with socket.socket() as somebody_elses:
        somebody_elses.bind(("127.0.0.1", 0))
        somebody_elses.listen(1)
        taken = str(somebody_elses.getsockname()[1])

        code, printed = await pods.run_pod(
            ASKS_ITS_DATABASE_SERVICE, "", {"DATABASE_API_PORT": taken}
        )

    assert code != 0
    assert "The pod's database service ended as it started" in printed
    assert "error while attempting to bind on address" in printed
    assert "it answers" not in printed


@pytest.mark.asyncio
async def test_a_pod_that_hangs_shows_the_last_it_printed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pods, "POD_DEADLINE_SECONDS", 10)

    with pytest.raises(AssertionError, match="didn't end in time.*\\n.*as far as this"):
        await pods.run_pod(
            "import time; print('as far as this', flush=True); time.sleep(600)", "", {}
        )


@pytest.mark.skipif(
    sys.platform == "win32", reason="Windows has no process groups to end"
)
@pytest.mark.asyncio
async def test_what_a_pod_leaves_behind_ends_with_it() -> None:
    """And doesn't hold its test, by the stdout that it keeps open."""
    leaves_one = """
        import subprocess, sys
        left = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        print(left.pid)
        """

    async with asyncio.timeout(30):
        code, printed = await pods.run_pod(textwrap.dedent(leaves_one), "", {})

    assert code == 0
    await _gone(int(printed))


@pytest.mark.asyncio
async def test_talking_that_fails_is_said_with_what_the_pod_did() -> None:
    async def fails(_: asyncio.StreamWriter) -> None:
        raise ValueError("the test's own")

    async def finds_it_gone(_: asyncio.StreamWriter) -> None:
        raise ConnectionResetError()

    with pytest.raises(AssertionError, match=r"Talking to the pod failed \(ValueError"):
        await pods.run_pod("input(); input()", "", {}, talk=fails)
    with pytest.raises(AssertionError, match="The pod ended with exit code 5"):
        await pods.run_pod(
            "import sys, time; time.sleep(1); sys.exit(5)", "", {}, talk=finds_it_gone
        )


@pytest.mark.asyncio
async def test_a_pod_that_ends_before_it_is_told_anything_still_says_why(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def finds_it_gone(_: asyncio.StreamWriter) -> None:
        raise ConnectionResetError()

    monkeypatch.setattr(asyncio.StreamWriter, "drain", finds_it_gone)

    code, printed = await pods.run_pod("import sys; print('no'); sys.exit(4)", "", {})

    assert (code, printed.strip()) == (4, "no")


@pytest.mark.asyncio
async def test_nobody_waits_to_tell_something_to_a_pod_that_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pods, "POD_DEADLINE_SECONDS", 30)

    async def says_nothing(_: asyncio.StreamWriter) -> None:
        await asyncio.Event().wait()

    code, printed = await pods.run_pod(
        "import sys; print('gone'); sys.exit(3)", "", {}, talk=says_nothing
    )

    assert (code, printed.strip()) == (3, "gone")


def test_a_port_is_never_one_the_system_gives_to_whoever_asks_for_any() -> None:
    for _ in range(20):
        port = pods.free_port()
        assert 20_000 <= port < 32_000
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))


def test_a_port_that_is_taken_is_passed_over(monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        taken = sock.getsockname()[1]
        free = next(port for port in range(taken + 1, 65_536) if _can_be_bound(port))
        monkeypatch.setattr(pods, "_PORTS", [taken, free])

        assert {pods.free_port() for _ in range(20)} == {free}


async def _gone(pid: int) -> None:
    """The system needs a moment to end what was killed, and its parent to hear of it."""
    async with asyncio.timeout(10):
        with suppress(psutil.NoSuchProcess):
            while psutil.Process(pid).status() != psutil.STATUS_ZOMBIE:
                await asyncio.sleep(0.05)


def _can_be_bound(port: int) -> bool:
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
        return True
