"""A pod of a test that can't do its work ends at once and says why, instead of keeping
its test waiting."""

import asyncio
import socket
import textwrap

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

    with pytest.raises(AssertionError, match="TimeoutError.*\\n.*as far as this"):
        await pods.run_pod(
            "import time; print('as far as this', flush=True); time.sleep(600)", "", {}
        )


@pytest.mark.asyncio
async def test_what_a_pod_leaves_behind_does_not_hold_its_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pods, "LAST_WORDS_SECONDS", 1)
    leaves_one = """
        import subprocess, sys
        left = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        print(left.pid)
        """

    async with asyncio.timeout(30):
        code, printed = await pods.run_pod(textwrap.dedent(leaves_one), "", {})

    left = psutil.Process(int(printed))
    try:
        assert code == 0 and left.is_running()
    finally:
        left.kill()
        left.wait()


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


def _can_be_bound(port: int) -> bool:
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
        return True
