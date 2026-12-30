"""SpinTestServer's service lifecycle: which service processes it starts,
that tests get it only once the services they call answer, and how start-up
and the session's end fail when one of them dies."""

import asyncio
import os
import time
from collections.abc import AsyncIterator, Callable, Iterator
from multiprocessing import Process
from unittest.mock import AsyncMock

import pytest
from anyio.from_thread import start_blocking_portal

from backend.api import rest_api
from backend.data import api_activity
from backend.data.db_manager import DatabaseManager
from backend.executor import Scheduler
from backend.util.process import AppProcess
from backend.util.service_e2e_test_support import HANG_SECONDS
from backend.util.test import SpinTestServer
from backend.util.testing import DroppedCancel, cancel_left_running


class _HealthCheck:
    """A stand-in service's health check, which passes while `up` is set.
    `asked_again` is set once it has been answered twice: whoever asked didn't
    take the first answer for a yes. `while_asked` runs while the caller waits
    for its answer."""

    def __init__(self) -> None:
        self.up = asyncio.Event()
        self.up.set()
        self.asked_again = asyncio.Event()
        self.while_asked: Callable[[], None] = lambda: None
        self._answered = False

    async def answer(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        await reader.readuntil(b"\r\n\r\n")
        self.while_asked()
        status = "200 OK" if self.up.is_set() else "503 Service Unavailable"
        writer.write(
            f"HTTP/1.1 {status}\r\nContent-Length: 0\r\n"
            "Connection: close\r\n\r\n".encode()
        )
        await writer.drain()
        writer.close()
        if self._answered:
            self.asked_again.set()
        self._answered = True


@pytest.fixture(autouse=True)
async def health_checks(mocker) -> AsyncIterator[dict[str, _HealthCheck]]:
    """The health checks of the services tests call, by service name, each on
    a port of its own."""
    checks = {"DatabaseManager": _HealthCheck(), "Scheduler": _HealthCheck()}
    listening = []
    for service in (DatabaseManager, Scheduler):
        check = checks[service.__name__]
        listener = await asyncio.start_server(check.answer, "localhost", 0)
        port = listener.sockets[0].getsockname()[1]
        mocker.patch.object(service, "get_port", return_value=port)
        listening.append(listener)
    yield checks
    for listener in listening:
        listener.close()


@pytest.fixture
def stand_in_services(mocker) -> Iterator[tuple[dict[str, int], dict[str, Process]]]:
    """Have ``SpinTestServer`` start a stand-in process for each service, and
    skip its database and Redis work. A service named in the yielded exit
    codes gets a stand-in that exits at once with that code; the others sleep
    until stopped. Also yields the stand-ins, by service name."""
    exit_codes: dict[str, int] = {}
    stand_ins: dict[str, Process] = {}

    def start(service: AppProcess, **kwargs) -> int:
        exit_code = exit_codes.get(service.service_name)
        if exit_code is None:
            process = Process(target=time.sleep, args=(600,), daemon=True)
            process.start()
        else:
            process = Process(target=os._exit, args=(exit_code,), daemon=True)
            process.start()
            process.join()
        service.process = stand_ins[service.service_name] = process
        return process.pid or 0

    mocker.patch.object(AppProcess, "start", autospec=True, side_effect=start)
    mocker.patch.dict(rest_api.app.dependency_overrides)
    mocker.patch("backend.util.test.initialize_blocks", AsyncMock())
    mocker.patch("backend.util.test.create_default_user", AsyncMock())
    mocker.patch("backend.data.db.connect", AsyncMock())
    mocker.patch("backend.data.db.disconnect", AsyncMock())
    mocker.patch("backend.data.redis_client.disconnect_async", AsyncMock())
    yield exit_codes, stand_ins
    for process in stand_ins.values():
        process.kill()
        process.join()


async def test_the_server_starts_every_service_but_the_rest_api(stand_in_services):
    """Tests call the REST API in process, so its own server process would
    only run start-up work (data migrations included) against the test
    database."""
    _, stand_ins = stand_in_services

    async with SpinTestServer():
        assert sorted(stand_ins) == [
            "DatabaseManager",
            "ExecutionManager",
            "NotificationManager",
            "Scheduler",
        ]

    assert not any(process.is_alive() for process in stand_ins.values())


@pytest.mark.parametrize("late", ["DatabaseManager", "Scheduler"])
async def test_the_server_is_ready_only_once_the_services_tests_call_answer(
    stand_in_services, health_checks, late
):
    """A process that runs may not answer yet, and a test's first call to it
    would fail."""
    health_checks[late].up.clear()
    server = SpinTestServer()

    entering = asyncio.create_task(server.__aenter__())
    asked = asyncio.create_task(health_checks[late].asked_again.wait())
    await asyncio.wait({entering, asked}, return_when=asyncio.FIRST_COMPLETED)
    assert not entering.done()

    health_checks[late].up.set()
    assert await entering is server
    await server.__aexit__(None, None, None)


async def test_a_service_that_dies_before_it_answers_is_named(
    stand_in_services, health_checks
):
    _, stand_ins = stand_in_services
    health_checks["Scheduler"].up.clear()

    entering = asyncio.create_task(SpinTestServer().__aenter__())
    asked = asyncio.create_task(health_checks["Scheduler"].asked_again.wait())
    await asyncio.wait({entering, asked}, return_when=asyncio.FIRST_COMPLETED)
    stand_ins["Scheduler"].kill()
    stand_ins["Scheduler"].join()

    with pytest.raises(RuntimeError, match=r"Scheduler \(exit code -9\)"):
        await entering
    assert not any(process.is_alive() for process in stand_ins.values())


async def test_a_service_that_dies_while_the_others_answer_is_named(
    stand_in_services, health_checks
):
    """No health check says that the execution manager has gone."""
    _, stand_ins = stand_in_services

    def execution_manager_dies() -> None:
        stand_ins["ExecutionManager"].kill()
        stand_ins["ExecutionManager"].join()

    health_checks["Scheduler"].while_asked = execution_manager_dies

    with pytest.raises(RuntimeError, match="during start-up") as refused:
        async with SpinTestServer():
            pass

    assert "ExecutionManager (exit code -9)" in str(refused.value)


async def test_the_server_refuses_a_service_that_exited_during_start_up(
    stand_in_services,
):
    exit_codes, stand_ins = stand_in_services
    exit_codes["Scheduler"] = 3

    with pytest.raises(RuntimeError) as refused:
        async with SpinTestServer():
            pass

    assert "Scheduler (exit code 3)" in str(refused.value)
    assert "DatabaseManager" not in str(refused.value)
    # The others are stopped too: one left running would hang the session
    # at exit, which joins every child process.
    assert len(stand_ins) > 1
    assert not any(process.is_alive() for process in stand_ins.values())


async def test_a_failed_start_up_stops_the_services_and_keeps_its_error(
    stand_in_services, mocker
):
    """Cleanup after a failed start-up can fail too. The services are still
    stopped, and the start-up error is the one raised."""
    _, stand_ins = stand_in_services
    mocker.patch(
        "backend.util.test.create_default_user",
        AsyncMock(side_effect=RuntimeError("start-up failed")),
    )
    mocker.patch(
        "backend.data.db.disconnect",
        AsyncMock(side_effect=RuntimeError("disconnect failed")),
    )

    with pytest.raises(RuntimeError, match="start-up failed"):
        async with SpinTestServer():
            pass

    assert len(stand_ins) == 4
    assert not any(process.is_alive() for process in stand_ins.values())


async def test_a_service_that_fails_to_start_does_not_keep_the_others_running(
    stand_in_services, mocker
):
    """The services start one at a time, so the ones started before it are
    running when it fails, and are stopped."""
    _, stand_ins = stand_in_services
    mocker.patch.object(Scheduler, "start", side_effect=OSError("fork failed"))

    with pytest.raises(OSError, match="fork failed"):
        async with SpinTestServer():
            pass

    assert sorted(stand_ins) == ["DatabaseManager", "ExecutionManager"]
    assert not any(process.is_alive() for process in stand_ins.values())


async def test_a_service_that_fails_to_stop_does_not_keep_the_others_running(
    stand_in_services, mocker
):
    _, stand_ins = stand_in_services
    real_stop = AppProcess.stop

    def stop(service: AppProcess) -> None:
        if service.service_name == "Scheduler":
            raise RuntimeError("Scheduler failed to stop")
        real_stop(service)

    mocker.patch.object(AppProcess, "stop", autospec=True, side_effect=stop)

    with pytest.raises(RuntimeError, match="Scheduler failed to stop"):
        async with SpinTestServer():
            pass

    others = [name for name in stand_ins if name != "Scheduler"]
    assert len(others) == 3
    assert not any(stand_ins[name].is_alive() for name in others)


async def test_a_dead_service_is_still_named_when_cleanup_fails(
    stand_in_services, mocker
):
    """A failing disconnect at the end must not hide the service that died:
    the dead service is the error raised, with the cleanup error as its
    cause."""
    _, stand_ins = stand_in_services
    mocker.patch(
        "backend.data.db.disconnect",
        AsyncMock(side_effect=RuntimeError("disconnect failed")),
    )

    with pytest.raises(RuntimeError, match="during the session") as reported:
        async with SpinTestServer():
            stand_ins["Scheduler"].kill()
            stand_ins["Scheduler"].join()

    assert "Scheduler (exit code -9)" in str(reported.value)
    assert str(reported.value.__cause__) == "disconnect failed"
    assert not any(process.is_alive() for process in stand_ins.values())


async def test_the_server_names_a_service_that_died_during_the_session(
    stand_in_services,
):
    """A service can die after start-up has finished. The session's end names
    it, instead of the run passing with a dead service."""
    _, stand_ins = stand_in_services

    with pytest.raises(RuntimeError) as reported:
        async with SpinTestServer():
            stand_ins["Scheduler"].kill()
            stand_ins["Scheduler"].join()

    assert "during the session" in str(reported.value)
    assert "Scheduler (exit code -9)" in str(reported.value)
    assert "DatabaseManager" not in str(reported.value)
    assert not any(process.is_alive() for process in stand_ins.values())


async def test_a_service_that_dies_while_the_session_disconnects_is_named(
    stand_in_services, mocker
):
    """The services are checked after the disconnects, just before they are
    stopped, so one that dies while the session disconnects is named too."""
    _, stand_ins = stand_in_services

    def die_while_disconnecting() -> None:
        stand_ins["Scheduler"].kill()
        stand_ins["Scheduler"].join()

    mocker.patch(
        "backend.data.redis_client.disconnect_async",
        AsyncMock(side_effect=die_while_disconnecting),
    )

    with pytest.raises(RuntimeError, match=r"Scheduler \(exit code -9\)"):
        async with SpinTestServer():
            pass

    assert not any(process.is_alive() for process in stand_ins.values())


async def test_no_request_counts_are_written_once_the_session_disconnects(
    stand_in_services, mocker
):
    """Writing them opens a Redis client again, just before the loop ends."""
    mocker.patch.object(api_activity, "_tally", api_activity._Tally())
    mocker.patch.object(api_activity, "_FLUSH_INTERVAL_SECONDS", 0.01)
    connected = True
    written_connected: list[bool] = []
    stopped_at_disconnect: list[bool] = []
    first_write = asyncio.Event()

    async def write(counts: dict) -> None:
        written_connected.append(connected)
        first_write.set()

    def disconnect() -> None:
        nonlocal connected
        connected = False
        flusher = api_activity._tally._flusher
        stopped_at_disconnect.append(flusher is None or flusher.done())
        # A request the disconnect waited for is counted too.
        api_activity._tally._counts["api_requests:internal:day", "user"] += 1

    mocker.patch.object(api_activity, "_write", write)
    mocker.patch(
        "backend.data.redis_client.disconnect_async",
        AsyncMock(side_effect=disconnect),
    )

    flusher: asyncio.Task[None] | None = None
    try:
        async with SpinTestServer():
            api_activity._tally.add("api_requests:internal:day", "user")
            await asyncio.wait_for(first_write.wait(), HANG_SECONDS)
            api_activity._tally.add("api_requests:internal:day", "user")
            flusher = api_activity._tally._flusher

        assert stopped_at_disconnect == [True]
        # One still running may write yet, whatever it has written so far.
        assert flusher is not None and flusher.done()
        assert all(written_connected)
    finally:
        if flusher is not None:
            await cancel_left_running(flusher)


async def test_a_counter_task_that_drops_its_cancel_is_still_stopped(
    stand_in_services, mocker
):
    mocker.patch.object(api_activity, "_tally", api_activity._Tally())
    mocker.patch.object(api_activity, "_FLUSH_INTERVAL_SECONDS", 0.01)
    mocker.patch("backend.util.test._STOP_WRITING_SECONDS", 0.05)
    dropped = DroppedCancel()
    # The call the task awaits itself: inside it, wait_for passes a cancel on
    # that the write drops. Left alone, the task then goes on for ever.
    mocker.patch.object(api_activity._tally, "flush", dropped.call)
    flusher: asyncio.Task[None] | None = None
    try:
        async with asyncio.timeout(HANG_SECONDS), SpinTestServer():
            api_activity._tally.add("api_requests:internal:day", "user")
            await dropped.in_flight.wait()
            flusher = api_activity._tally._flusher

        assert dropped.dropped
        assert flusher is not None and flusher.done()
    finally:
        if flusher is not None:
            await cancel_left_running(flusher)


async def test_a_counter_task_another_loop_replaced_is_stopped_too(
    stand_in_services, mocker
):
    """A ``TestClient`` serves requests on a loop of its own, and the task that
    starts there takes the session's place in the tally."""
    mocker.patch.object(api_activity, "_tally", api_activity._Tally())
    mocker.patch.object(api_activity, "_write", AsyncMock())
    flusher: asyncio.Task[None] | None = None
    try:
        async with SpinTestServer():
            api_activity._tally.add("api_requests:internal:day", "user")
            flusher = api_activity._tally._flusher
            with start_blocking_portal() as portal:
                portal.call(
                    api_activity._tally.add, "api_requests:internal:day", "user"
                )
            assert api_activity._tally._flusher is not flusher

        assert flusher is not None and flusher.done()
    finally:
        if flusher is not None:
            await cancel_left_running(flusher)


async def test_an_error_in_the_session_is_not_replaced_by_a_dead_service(
    stand_in_services,
):
    _, stand_ins = stand_in_services

    with pytest.raises(ValueError, match="session failed") as failure:
        async with SpinTestServer():
            stand_ins["Scheduler"].kill()
            stand_ins["Scheduler"].join()
            raise ValueError("session failed")

    assert "during the session" not in str(failure.value)
    assert not any(process.is_alive() for process in stand_ins.values())


async def test_a_failing_cleanup_does_not_replace_an_error_in_the_session(
    stand_in_services, mocker
):
    """As at start-up, the session's own error is the one raised, and the
    services are still stopped."""
    _, stand_ins = stand_in_services
    mocker.patch(
        "backend.data.redis_client.disconnect_async",
        AsyncMock(side_effect=RuntimeError("disconnect failed")),
    )

    with pytest.raises(ValueError, match="session failed"):
        async with SpinTestServer():
            raise ValueError("session failed")

    assert len(stand_ins) == 4
    assert not any(process.is_alive() for process in stand_ins.values())
