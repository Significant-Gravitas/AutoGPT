import gc
import importlib
import logging
import multiprocessing
import signal
import threading
import time
import weakref

import pytest

from backend.util import process as process_module
from backend.util.process import STOP_TIMEOUT_SECONDS, AppProcess
from backend.util.settings import AppEnvironment


def _ignore_sigterm_forever(ready):
    """A child that takes the SIGTERM and does nothing about it."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    ready.set()
    while True:
        time.sleep(0.05)


class _NoopProcess(AppProcess):
    def run(self):
        pass


class _FakeProcess:
    """Stands in for ``multiprocessing.Process`` so the joins can be inspected.

    ``alive_after_terminate`` says whether the child acts on the SIGTERM. One
    that does not must be escalated rather than waited on again.
    """

    def __init__(self, alive_after_terminate: bool):
        self.pid = 4242
        self.joins: list[float | None] = []
        self.terminated = False
        self.killed = False
        self._alive = True
        self._alive_after_terminate = alive_after_terminate

    def terminate(self):
        self.terminated = True
        self._alive = self._alive_after_terminate

    def kill(self):
        self.killed = True
        self._alive = False

    def is_alive(self):
        return self._alive

    def join(self, timeout=None):
        self.joins.append(timeout)


def test_stop_bounds_the_join_on_a_responsive_child():
    service = _NoopProcess()
    child = _FakeProcess(alive_after_terminate=False)
    service.process = child  # type: ignore[assignment]

    service.stop()

    assert child.terminated
    # The timeout is the whole point: an unbounded join here wedges whoever is
    # shutting the service down.
    assert child.joins == [STOP_TIMEOUT_SECONDS]
    assert not child.killed
    assert service.process is None


def test_stop_escalates_to_kill_when_the_child_ignores_the_signal(caplog):
    service = _NoopProcess()
    child = _FakeProcess(alive_after_terminate=True)
    service.process = child  # type: ignore[assignment]

    with caplog.at_level(logging.WARNING, logger=process_module.__name__):
        service.stop()

    assert child.killed
    assert child.joins == [STOP_TIMEOUT_SECONDS, STOP_TIMEOUT_SECONDS]
    assert "ignored SIGTERM" in caplog.text
    assert service.process is None


def test_stop_returns_even_when_a_real_child_ignores_sigterm(monkeypatch):
    """The same guarantee, against a real process and a real signal."""
    monkeypatch.setattr(process_module, "STOP_TIMEOUT_SECONDS", 2)

    service = _NoopProcess()
    ready = multiprocessing.Event()
    child = multiprocessing.Process(
        target=_ignore_sigterm_forever, args=(ready,), daemon=True
    )
    child.start()
    # Without this the child may simply have died on startup, and every
    # assertion below would pass for the wrong reason.
    assert ready.wait(timeout=30), "the child never came up ignoring SIGTERM"
    service.process = child

    returned = threading.Event()

    def _stop():
        service.stop()
        returned.set()

    # `stop` runs on a side thread so an unbounded join fails the assertion
    # below instead of hanging the whole session -- which is exactly how this
    # bug presented in the first place.
    threading.Thread(target=_stop, daemon=True).start()

    try:
        assert returned.wait(timeout=30), "stop() never returned: the join is unbounded"
        assert not child.is_alive()
        assert service.process is None
    finally:
        if child.is_alive():
            child.kill()
            child.join(timeout=10)


def _drain_then_end(ready, drain_seconds):
    """A child that, told to stop, finishes its work for *drain_seconds*, then
    ends of itself."""

    def drain(signum, frame):
        time.sleep(drain_seconds)
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, drain)
    ready.set()
    while True:
        time.sleep(0.05)


class _DrainingProcess(_NoopProcess):
    drain_seconds = 30


def test_stop_waits_out_the_drain_before_it_kills(monkeypatch):
    """A process that drains its work once told to stop, as an RPC service
    does (`AppService.drain_seconds`), gets its drain on top of the stop's own
    wait: a real child still draining after that wait ends of itself, not
    killed. Its 3 s drain outlasts the stop's own 1 s wait here, and is a
    tenth of the 31 s the stop gives it."""
    monkeypatch.setattr(process_module, "STOP_TIMEOUT_SECONDS", 1)
    service = _DrainingProcess()
    ready = multiprocessing.Event()
    child = multiprocessing.Process(
        target=_drain_then_end, args=(ready, 3), daemon=True
    )
    child.start()
    assert ready.wait(timeout=30), "the child never came up draining on SIGTERM"
    service.process = child

    try:
        service.stop()
        assert child.exitcode == 0
    finally:
        if child.is_alive():
            child.kill()
            child.join(timeout=10)


def test_stop_is_a_noop_without_a_process():
    service = _NoopProcess()
    assert service.process is None
    service.stop()
    assert service.process is None


class _UnstartableProcess:
    """A ``multiprocessing.Process`` whose start fails, as a failed fork does."""

    def __init__(self, **_kwargs):
        pass

    def start(self):
        raise OSError("fork failed")


def test_a_process_that_failed_to_start_is_not_kept(monkeypatch):
    """stop() terminates the process start() kept, and an unstarted one can't
    be terminated. Kept, it would make stop() raise, and a caller stopping
    several services in turn would leave the rest running."""
    monkeypatch.setattr(process_module, "Process", _UnstartableProcess)
    monkeypatch.setattr(process_module, "check_secrets", lambda: None)
    monkeypatch.setattr(process_module, "internal_api_key", lambda: None)
    service = _NoopProcess()

    with pytest.raises(OSError, match="fork failed"):
        service.start(background=True)

    assert service.process is None
    service.stop()


STARTS_FLAGS = [
    "before_threads",
    "initialize_flags",
    "run",
    "cleanup",
    "shutdown_flags",
]
NO_FLAGS = ["before_threads", "run", "cleanup"]


@pytest.mark.parametrize(
    "service, lifecycle",
    [
        ("backend.api.rest_api.AgentServer", STARTS_FLAGS),
        ("backend.copilot.executor.manager.CoPilotExecutor", STARTS_FLAGS),
        ("backend.data.db_manager.DatabaseManager", STARTS_FLAGS),
        ("backend.executor.manager.ExecutionManager", STARTS_FLAGS),
        ("backend.executor.scheduler.Scheduler", STARTS_FLAGS),
        ("backend.notifications.notifications.NotificationManager", STARTS_FLAGS),
        ("backend.platform_linking.manager.PlatformLinkingManager", STARTS_FLAGS),
        ("backend.api.ws_api.WebsocketServer", NO_FLAGS),
        ("backend.executor.batch_executor.BatchExecutor", NO_FLAGS),
        ("backend.copilot.bot.app.CoPilotChatBridge", NO_FLAGS),
        ("backend.cli.main.MainApp", NO_FLAGS),
    ],
)
def test_a_service_that_reads_flags_starts_them_before_it_runs(
    mocker, service, lifecycle
):
    """Otherwise its first flag read waits for the vendor's first load."""
    module, name = service.rsplit(".", 1)
    instance = object.__new__(getattr(importlib.import_module(module), name))
    order = _record_lifecycle(mocker, instance)
    mocker.patch.object(process_module.config, "app_env", AppEnvironment.PRODUCTION)

    instance.execute_run_command(silent=False)

    assert order == lifecycle


def test_local_starts_no_flags(mocker):
    instance = _NoopProcess()
    order = _record_lifecycle(mocker, instance)
    mocker.patch.object(process_module.config, "app_env", AppEnvironment.LOCAL)

    instance.execute_run_command(silent=False)

    assert order == NO_FLAGS


@pytest.fixture
def unfrozen_heap():
    """Left as it was found: frozen, as the tests after it need
    (``pytest_collection_finish`` in ``backend/conftest.py``), or not."""
    # Python 3.12 has a few hundred objects frozen from the start.
    was_frozen = gc.get_freeze_count() > len(gc.get_objects(generation=2))
    gc.unfreeze()
    yield
    if was_frozen:
        gc.collect()
        gc.freeze()
    else:
        gc.unfreeze()


def test_freezing_exempts_the_live_heap_from_full_collections(unfrozen_heap):
    assert gc.get_freeze_count() == 0

    process_module.freeze_startup_heap()

    assert gc.get_freeze_count() > 0


def test_garbage_left_by_startup_is_collected_not_frozen(unfrozen_heap):
    class Node:
        cycle: object

    # Only the helper's own collection may free the cycle, not an automatic one.
    gc.disable()
    try:
        node = Node()
        node.cycle = node
        alive = weakref.ref(node)
        del node

        process_module.freeze_startup_heap()
    finally:
        gc.enable()

    assert alive() is None


def _record_lifecycle(mocker, instance: AppProcess) -> list[str]:
    order: list[str] = []

    def record(step: str):
        return lambda *args, **kwargs: order.append(step)

    mocker.patch.object(
        process_module, "initialize_feature_flags", record("initialize_flags")
    )
    mocker.patch.object(
        process_module, "shutdown_feature_flags", record("shutdown_flags")
    )
    mocker.patch.object(instance, "before_threads", record("before_threads"))
    mocker.patch.object(instance, "run", record("run"))
    mocker.patch.object(instance, "cleanup", record("cleanup"))
    # Keeps the test runner's own signal handlers and service name.
    mocker.patch.object(process_module.signal, "signal")
    mocker.patch.object(process_module, "set_service_name")
    return order
