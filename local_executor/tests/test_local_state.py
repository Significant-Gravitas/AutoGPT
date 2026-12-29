"""What the daemon says of itself on this computer, and the pause and the
stop another program here asks of it (local_state)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import stat
import subprocess
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import websockets
from websockets.frames import Close

import autogpt_local_executor.daemon as daemon_module
from autogpt_local_executor import auth, cli, handlers, local_state
from autogpt_local_executor.audit import AuditWriter
from autogpt_local_executor.config import ShimConfig
from autogpt_local_executor.daemon import (
    DaemonAuthenticationError,
    DaemonPreflightError,
    NoSignInError,
    ShimDaemon,
    TokenRefreshUnavailableError,
)
from autogpt_local_executor.local_state import (
    CONNECTED,
    CONNECTING,
    FIRST_LOOKS,
    PAUSED,
    STARTING,
    STOPPED,
    AlreadyRunning,
    Asked,
    DaemonState,
    State,
)
from autogpt_local_executor.protocol import (
    DirectoryListRequestMessage,
    DirectoryListRequestPayload,
    ErrorCode,
    ErrorMessage,
    FileStatMessage,
    FileStatPayload,
    HelloAckMessage,
    HelloAckPayload,
    SessionRevokedMessage,
    SessionRevokedPayload,
    dump_message,
    make_ack,
    now_ts,
    parse_message,
)
from autogpt_local_executor.session_grants import RootBinding

# What a person must never be shown for the program's parts: these
# sentences are shown as they are.
PARTS = ("shim", "daemon", "executor", "cua-driver", "websocket")
# What the keychain holds for the sign-in, which the state must never.
SIGNED_IN_WITH = "what the keychain holds"


@pytest.fixture(autouse=True)
def _short_ticks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Have the daemon look at its local state often: a test waits for what
    it does about a pause or a stop, however long that takes."""
    monkeypatch.setattr(daemon_module, "TICK_SECONDS", 0.01)


def _config(tmp_path: Path, **more: Any) -> ShimConfig:
    settings: dict[str, Any] = {
        "session_id": None,
        "machine_id": "machine-1",
        "allowed_root": tmp_path / "a-folder-of-the-persons",
        "audit_log_path": tmp_path / "audit.log",
    }
    return ShimConfig(**{**settings, **more})


class _Clock:
    def __init__(self, now: float = 1_700_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _written(where: Path) -> dict[str, Any]:
    return json.loads((where / "status.json").read_bytes())


def _state(phase: str, *, why: str | None = None, live: bool = True, **more: Any) -> State:
    fields: dict[str, Any] = {
        "phase": phase,
        "since": 1_700_000_000.0,
        "why": why,
        "signed_in": True,
        "computer_use": False,
        "busy": False,
        "last_work_at": None,
        "pid": 1,
        "written_at": 1_700_000_000.0,
        "live": live,
    }
    return State(**{**fields, **more})


async def _until(holds: Callable[[], bool], what: str) -> None:
    deadline = asyncio.get_running_loop().time() + 30
    while not holds():
        assert asyncio.get_running_loop().time() < deadline, f"never happened: {what}"
        await asyncio.sleep(0.01)


# ── What a reader makes of the file ──────────────────────────────────────────


@pytest.mark.parametrize(
    ("state", "sentence"),
    [
        (None, "Not running."),
        (_state(STARTING), "Starting."),
        (_state(CONNECTING), "Connecting."),
        (_state(CONNECTING, why="retrying"), "Can't reach AutoGPT right now. Trying again."),
        (_state(PAUSED), "Paused."),
        (_state(STOPPED, why="signed_out", live=False), "Not signed in."),
        (
            _state(STOPPED, why="refused", live=False),
            "AutoGPT didn't accept this computer's sign-in. Sign in again; the logs say why.",
        ),
        (
            _state(STOPPED, why="replaced", live=False),
            "Another copy of AutoGPT connected as this computer.",
        ),
        (_state(STOPPED, why="a word a later version added", live=False), local_state.WHY["ended"]),
        (_state(CONNECTED, busy=True), "A chat is using this computer."),
        # Whatever the file says, once its daemon has died or hangs.
        (_state(CONNECTED, live=False), "Not running."),
        (_state(PAUSED, live=False), "Not running."),
    ],
)
def test_the_state_reads_as_a_sentence(state: State | None, sentence: str) -> None:
    assert local_state.describe(state, now=1_700_000_100.0) == sentence


def test_a_connection_says_since_when() -> None:
    since = 1_700_000_000.0
    at = time.strftime("%H:%M", time.localtime(since))

    assert local_state.describe(_state(CONNECTED, since=since), now=since + 3600) == (
        f"Connected since {at}."
    )


def test_no_sentence_names_a_part_of_the_program() -> None:
    sentences = [*local_state.WHY.values(), local_state.NOT_RUNNING]
    sentences += [local_state.describe(_state(phase)) for phase in (STARTING, CONNECTING, PAUSED)]

    named = [text for text in sentences for part in PARTS if part in text.lower()]

    assert not named


@pytest.mark.parametrize(
    ("age", "runs", "live"),
    [
        (0.0, True, True),
        (local_state.STALE_SECONDS, True, True),
        # It hangs: its process is there, and has stopped writing.
        (local_state.STALE_SECONDS + 1, True, False),
        # It died without a last word.
        (0.0, False, False),
        # The clock was set back since: an old file must not read as new.
        (-(local_state.STALE_SECONDS + 1), True, False),
    ],
)
def test_a_state_stands_only_while_it_is_fresh_and_its_process_runs(
    tmp_path: Path, age: float, runs: bool, live: bool
) -> None:
    clock = _Clock()
    state = DaemonState(tmp_path, clock=clock)
    state.set(CONNECTED)
    state._put(state._payload())
    clock.now += age

    read = local_state.read(tmp_path, clock=clock, runs=lambda _pid: runs)

    assert read is not None and read.phase == CONNECTED
    assert read.live is live
    assert read.connected is live
    assert (local_state.describe(read, now=clock.now) == "Not running.") is not live


def test_a_time_no_clock_gives_doesnt_stop_a_reader() -> None:
    assert local_state.describe(_state(CONNECTED, since=1e300), now=1.0) == "Connected."


def test_a_write_that_was_under_way_doesnt_replace_the_last_word(tmp_path: Path) -> None:
    """A heartbeat's write runs in a thread the daemon's stop doesn't wait
    for. One that finished after the stop put `connected` over the last
    word, and why the daemon stopped was lost."""
    state = DaemonState(tmp_path)
    state.set(CONNECTED)
    under_way = state._payload()

    state.close("signed_out")
    state._write(under_way)

    read = local_state.read(tmp_path)
    assert read is not None and (read.phase, read.why) == (STOPPED, "signed_out")


def test_a_write_that_stalls_holds_neither_the_stop_nor_the_next_daemons_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A heartbeat's write stalled in a home folder that doesn't answer.
    The stop doesn't wait for it without end, and doesn't write beside it
    either: it keeps the lock, so that the write, whenever it lands, can't
    land on the state of a daemon started since."""
    monkeypatch.setattr(local_state, "CLOSE_WAIT_SECONDS", 0.05)
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "own"))
    config = _config(tmp_path)
    state = DaemonState.open(config)
    state.set(CONNECTED)
    under_way = state._payload()
    stalled, answers = threading.Event(), threading.Event()
    write = local_state.write_file

    def a_folder_that_doesnt_answer(path: Path, data: bytes) -> None:
        stalled.set()
        assert answers.wait(30)
        write(path, data)

    monkeypatch.setattr(local_state, "write_file", a_folder_that_doesnt_answer)
    heartbeat = threading.Thread(target=state._write, args=(under_way,))
    heartbeat.start()
    try:
        assert stalled.wait(30)

        state.close("stopped")

        # Not written beside the stalled write, and the lock not let go.
        assert _written(state.where)["phase"] == STARTING
        with pytest.raises(AlreadyRunning):
            DaemonState.open(config)
    finally:
        answers.set()
        heartbeat.join()
        # The process's end would let the lock go; the test does it here.
        assert state._lock is not None
        state._lock.close()

    # What landed is the stalled write, in a file no daemon has taken over.
    assert _written(state.where)["phase"] == CONNECTED


def test_a_last_word_that_stalls_holds_neither_the_stop_nor_the_next_daemons_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no write under way, the last word was written by the stop
    itself: in a home folder that doesn't answer, `start` couldn't end. It
    is waited for no longer than a write before it is, and the lock is kept
    beside it, as beside that one."""
    monkeypatch.setattr(local_state, "CLOSE_WAIT_SECONDS", 0.05)
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "own"))
    config = _config(tmp_path)
    state = DaemonState.open(config)
    state.set(CONNECTED)
    state._put(state._payload())
    stalled, answers = threading.Event(), threading.Event()
    write = local_state.write_file

    def a_folder_that_doesnt_answer(path: Path, data: bytes) -> None:
        stalled.set()
        assert answers.wait(30)
        write(path, data)

    monkeypatch.setattr(local_state, "write_file", a_folder_that_doesnt_answer)
    try:
        state.close("stopped")

        # The stop is back, with its write still where it stalled. (The
        # write's thread may not have got that far yet: waited for, not
        # assumed.)
        assert stalled.wait(30) and not answers.is_set()
        assert _written(state.where)["phase"] == CONNECTED
        with pytest.raises(AlreadyRunning):
            DaemonState.open(config)
    finally:
        answers.set()
        # Its thread lets the write go when it is done.
        assert state._writing.acquire(timeout=30)
        state._writing.release()
        # The process's end would let the lock go; the test does it here.
        assert state._lock is not None
        state._lock.close()

    assert _written(state.where)["phase"] == STOPPED


@pytest.mark.asyncio
async def test_a_write_that_stalls_doesnt_keep_a_pause_from_being_seen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The state was written and the pause looked for in one thread, the
    write first. Behind a write that stalled no look was made again: `pause`
    set its file and said so, and the daemon stayed connected and working."""
    monkeypatch.setattr(local_state, "WRITE_WAIT_SECONDS", 0.05)
    state = DaemonState(tmp_path)
    stalled, answers = threading.Event(), threading.Event()
    states_written = 0
    write = local_state.write_file

    def a_folder_that_takes_no_state(path: Path, data: bytes) -> None:
        nonlocal states_written
        if path.name == "status.json":
            states_written += 1
            stalled.set()
            assert answers.wait(30)
        write(path, data)

    monkeypatch.setattr(local_state, "write_file", a_folder_that_takes_no_state)
    try:
        first = await asyncio.wait_for(state.tick(), timeout=30)
        # The write's thread may not have got to the folder yet when the
        # tick gave up waiting for it: waited for, not assumed.
        assert await asyncio.to_thread(stalled.wait, 30) and not first.paused

        local_state.pause(tmp_path)
        state.set(CONNECTED)
        seen = await asyncio.wait_for(state.tick(), timeout=30)

        assert seen.paused
        # One write at a time: none was started beside the one that stalled.
        assert states_written == 1
    finally:
        answers.set()
    under_way = state._write_under_way
    assert under_way is not None
    await asyncio.to_thread(under_way.result, 30)

    # The folder answers again, and the state that waited is written. A
    # tick waits only a moment for its write (WRITE_WAIT_SECONDS), so the
    # write is waited for here: counted when it begins, it has not landed
    # yet on a machine that is slow to write.
    await asyncio.wait_for(state.tick(), timeout=30)
    written = state._write_under_way
    assert written is not None
    await asyncio.to_thread(written.result, 30)
    assert states_written == 2 and _written(tmp_path)["phase"] == CONNECTED


def test_a_last_word_is_not_live_and_still_says_why(tmp_path: Path) -> None:
    state = DaemonState(tmp_path)
    state.set(CONNECTED, signed_in=True)
    state.close("signed_out")

    read = local_state.read(tmp_path)

    assert read is not None and (read.phase, read.why, read.live) == (STOPPED, "signed_out", False)
    assert local_state.describe(read) == "Not signed in."


@pytest.mark.parametrize(
    "content",
    [None, b"", b"not json", b"[]", b'{"v": 2, "phase": "connected"}', b'{"v": 1}'],
    ids=["none", "empty", "text", "a list", "a later format", "no fields"],
)
def test_a_file_that_is_no_state_reads_as_none(tmp_path: Path, content: bytes | None) -> None:
    if content is not None:
        (tmp_path / "status.json").write_bytes(content)

    assert local_state.read(tmp_path) is None


def test_the_file_holds_only_what_is_listed(tmp_path: Path) -> None:
    state = DaemonState(tmp_path, computer_use=True)
    state.set(CONNECTING, why="retrying", signed_in=True)
    state.work_started()
    state.work_ended()
    state._put(state._payload())

    listed = {
        "v",
        "pid",
        "run",
        "written_at",
        "phase",
        "since",
        "why",
        "signed_in",
        "computer_use",
        "commands",
        "computer_use_problem",
        "busy",
        "last_work_at",
        "commands_running",
        "commands_waiting",
        "cpu_percent",
        "max_cpu_percent",
    }
    assert set(_written(tmp_path)) == listed
    # A name of its own for this run of the daemon, and nothing that names
    # the computer, the account or the sign-in.
    assert _written(tmp_path)["run"] == state.run != DaemonState(tmp_path).run
    assert len(state.run) == 16 and set(state.run) <= set("0123456789abcdef")

    # A last word holds the same, and the ask the daemon stopped for only
    # where it stopped for one.
    state.close("stopped")
    assert set(_written(tmp_path)) == listed
    yes = DaemonState(tmp_path)
    yes.accept(local_state.IdleStop(quiet=300.0, by=0.0, id="the-ask"))
    yes.close("stopped")
    assert set(_written(tmp_path)) == listed | {"answered"}


@pytest.mark.skipif(sys.platform == "win32", reason="a file there keeps its folder's ACL")
def test_the_state_is_its_owners_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "own"))
    config = _config(tmp_path)
    # Under a umask that would leave them open to everyone.
    previous = os.umask(0)
    try:
        state = DaemonState.open(config)
        local_state.pause(state.where)
        state.close("stopped")
    finally:
        os.umask(previous)

    assert stat.S_IMODE(state.where.stat().st_mode) == 0o700
    for name in ("status.json", "paused", "lock"):
        assert stat.S_IMODE((state.where / name).stat().st_mode) == 0o600, name


@pytest.mark.skipif(sys.platform == "win32", reason="a folder there keeps its parent's ACL")
def test_folders_made_on_the_way_to_the_state_are_the_owners_alone(tmp_path: Path) -> None:
    """Only the last folder was made for its owner. One above it, made
    under a loose umask, could be written by another account, which could
    then rename the daemon's folder, lock and pause and all."""
    previous = os.umask(0)
    try:
        local_state.write_file(tmp_path / "a" / "b" / "c" / "paused", b"")
        lock, free = local_state.take_lock(tmp_path / "d" / "e" / "lock")
    finally:
        os.umask(previous)

    assert free and lock is not None
    lock.close()
    for made in ("a", "a/b", "a/b/c", "d", "d/e"):
        assert stat.S_IMODE((tmp_path / made).stat().st_mode) == 0o700, made


def test_the_computer_is_in_use_for_a_while_after_a_chats_last_request(tmp_path: Path) -> None:
    clock = _Clock()
    state = DaemonState(tmp_path, clock=clock)
    state.set(CONNECTED)

    def in_use() -> bool:
        state._put(state._payload())
        read = local_state.read(tmp_path, clock=clock, runs=lambda _pid: True)
        assert read is not None
        return read.in_use(clock.now)

    assert not in_use()
    state.work_started()
    state.work_started()
    assert in_use()
    state.work_ended()
    assert in_use()
    state.work_ended()
    clock.now += local_state.IN_USE_SECONDS - 1
    assert in_use()
    clock.now += 2
    assert not in_use()


@pytest.mark.asyncio
async def test_the_file_is_written_when_something_changed_or_the_heartbeat_is_due(
    tmp_path: Path,
) -> None:
    clock = _Clock()
    state = DaemonState(tmp_path, clock=clock, monotonic=clock)

    await state.tick()
    first = _written(tmp_path)["written_at"]
    clock.now += local_state.HEARTBEAT_SECONDS / 2
    await state.tick()
    assert _written(tmp_path)["written_at"] == first

    state.set(CONNECTING)
    await state.tick()
    changed = _written(tmp_path)
    assert (changed["phase"], changed["written_at"]) == (CONNECTING, clock.now)

    clock.now += local_state.HEARTBEAT_SECONDS
    await state.tick()
    assert _written(tmp_path)["written_at"] == clock.now


def test_a_write_windows_refused_for_a_moment_goes_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows refuses to replace a file while a reader has it open. A
    pause or a stop asked for at that instant must not be lost."""
    replace = os.replace
    refusals = [PermissionError(13, "a reader has it open")] * (local_state.REPLACE_TRIES - 1)

    def refused_at_first(source: Any, target: Any) -> None:
        if refusals:
            raise refusals.pop()
        replace(source, target)

    monkeypatch.setattr(os, "replace", refused_at_first)
    local_state.ask_to_stop(tmp_path, 4321)
    assert local_state.stop_asked(tmp_path, 4321)

    # One that stays refused is an error, and leaves no file half written.
    refusals += [PermissionError(13, "still open")] * local_state.REPLACE_TRIES
    with pytest.raises(PermissionError):
        local_state.pause(tmp_path)
    assert not local_state.is_paused(tmp_path) and list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_the_heartbeat_goes_on_when_the_clock_is_set_back(tmp_path: Path) -> None:
    """The heartbeat went by the time of day. With the clock set back an
    hour, the next one was an hour off, and a reader took the daemon for
    one that had stopped."""
    time_of_day, since_start = _Clock(), _Clock(100.0)
    state = DaemonState(tmp_path, clock=time_of_day, monotonic=since_start)
    state.set(CONNECTED)
    await state.tick()

    time_of_day.now -= 3600
    since_start.now += local_state.HEARTBEAT_SECONDS
    await state.tick()

    assert _written(tmp_path)["written_at"] == time_of_day.now
    read = local_state.read(tmp_path, clock=time_of_day, runs=lambda _pid: True)
    assert read is not None and read.live


def test_a_sign_in_the_platform_refused_is_not_said_to_stand(tmp_path: Path) -> None:
    """The daemon had a sign-in and said so; the platform then refused it.
    `status` read "Not signed in." and, under it, "Signed in: yes"."""
    state = DaemonState(tmp_path)
    state.set(CONNECTING, signed_in=True)

    state.close("signed_out")

    read = local_state.read(tmp_path)
    assert read is not None and read.signed_in is False
    # A sign-in that was kept and not accepted is none that stands either,
    # nor is one AutoGPT took away from a computer that was connected: the
    # tray said "Sign in again" of that one, and offered Sign out.
    for ended_with in ("refused", "revoked"):
        ended = DaemonState(tmp_path)
        ended.set(CONNECTED, signed_in=True)
        ended.close(ended_with)
        read = local_state.read(tmp_path)
        assert read is not None and read.signed_in is False, ended_with
    # Any other end leaves what the daemon knew of the sign-in.
    kept = DaemonState(tmp_path)
    kept.set(CONNECTED, signed_in=True)
    kept.close("replaced")
    read = local_state.read(tmp_path)
    assert read is not None and read.signed_in is True


def test_a_process_that_ended_is_told_from_one_that_runs() -> None:
    ended = subprocess.Popen([sys.executable, "-c", "pass"])
    ended.wait()

    assert local_state.process_runs(os.getpid())
    assert not local_state.process_runs(ended.pid)
    assert not local_state.process_runs(0)


# ── One daemon for a deployment ──────────────────────────────────────────────


def test_a_second_daemon_for_the_deployment_does_not_start(tmp_path: Path) -> None:
    config = _config(tmp_path)
    first = DaemonState.open(config)
    try:
        first.set(CONNECTED)
        first._put(first._payload())

        with pytest.raises(AlreadyRunning) as refused:
            DaemonState.open(_config(tmp_path, audit_log_path=tmp_path / "another.log"))

        assert refused.value.pid == os.getpid()
        # The one that runs keeps its state.
        assert _written(first.where)["phase"] == CONNECTED
    finally:
        first.close("stopped")

    again = DaemonState.open(config)
    again.close("stopped")


@pytest.mark.asyncio
async def test_a_folder_the_state_cant_be_kept_in_doesnt_stop_the_daemon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shim's own folder is a file here, so nothing can be made in it.
    The computer still connects; `status` has nothing to say of it."""
    (tmp_path / "a-file").write_bytes(b"")
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "a-file"))
    config = _config(tmp_path)

    state = DaemonState.open(config)
    state.set(CONNECTED)
    asked = await state.tick()
    state.close("stopped")

    assert (asked.paused, asked.stop) == (False, False)
    assert local_state.read(local_state.folder(config)) is None
    assert not local_state.is_paused(local_state.folder(config))


@pytest.mark.asyncio
@pytest.mark.parametrize("told", ["while it waits", "before it has begun to wait"])
async def test_a_paused_daemon_that_is_told_to_stop_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, told: str
) -> None:
    """Without going round its loop with nothing to wait for: told before
    its run had begun to wait, it did, and nothing else ran again."""
    machine = _Machine(tmp_path, monkeypatch)
    local_state.pause(machine.where)
    begun = asyncio.Event()
    preflight = machine.daemon._preflight_or_raise

    async def held_preflight() -> None:
        await begun.wait()
        await preflight()

    monkeypatch.setattr(machine.daemon, "_preflight_or_raise", held_preflight)
    machine.start()
    assert machine.task is not None
    try:
        await machine.says(PAUSED)
        if told == "while it waits":
            begun.set()
            await _until(lambda: machine.daemon._running, "the run began")
            await asyncio.sleep(0.05)

        await machine.daemon.stop()
        begun.set()

        await asyncio.wait_for(machine.task, timeout=30)
    finally:
        await machine.stop()


def test_another_deployment_has_a_daemon_and_a_state_of_its_own(tmp_path: Path) -> None:
    hosted = DaemonState.open(_config(tmp_path))
    try:
        other = DaemonState.open(_config(tmp_path, platform_url="https://autogpt.example.test"))
        other.close("stopped")
    finally:
        hosted.close("stopped")

    assert other.where != hosted.where
    # However the same deployment is spelled.
    assert local_state.folder(_config(tmp_path)) == local_state.folder(
        _config(tmp_path, platform_url="HTTPS://Backend.AGPT.co:443/")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("supervisor", "status"), [(None, 78), ("launchd", 0)])
async def test_start_leaves_the_deployments_connection_to_the_daemon_that_has_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    supervisor: str | None,
    status: int,
) -> None:
    """Two daemons for one computer each ended the other's connection in
    turn. The second now stops with a status no supervisor restarts."""
    started: list[bool] = []
    monkeypatch.setattr(daemon_module, "ShimDaemon", lambda **_kwargs: started.append(True))
    if supervisor:
        monkeypatch.setenv("AUTOGPT_SHIM_SUPERVISOR", supervisor)
    config = _config(tmp_path)
    first = DaemonState.open(config)
    try:
        first.set(CONNECTED)
        first._put(first._payload())

        assert await cli._cmd_start(config) == status

        assert not started
        assert _written(first.where)["phase"] == CONNECTED
        assert f"(process {os.getpid()})" in capsys.readouterr().err
    finally:
        first.close("stopped")


@pytest.mark.asyncio
async def test_a_legacy_session_is_no_second_daemon_for_the_machine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    given: list[object] = []

    class Runs:
        def __init__(self, **kwargs: object) -> None:
            given.append(kwargs["local_state"])

        async def run(self) -> None:
            return None

    monkeypatch.setattr(daemon_module, "ShimDaemon", Runs)
    monkeypatch.setattr("autogpt_local_executor.auth.KeychainTokenStore", lambda _config: object())
    machine = DaemonState.open(_config(tmp_path))
    try:
        assert await cli._cmd_start(_config(tmp_path, session_id="session-1")) == 0
    finally:
        machine.close("stopped")

    assert given == [None]


# ── The daemon's own account of its connection ───────────────────────────────


class _Socket:
    """The platform's end of a connection: it answers HELLO, then carries
    nothing until either side closes it."""

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.closed = asyncio.Event()
        self.close_code: int | None = None

    async def send(self, raw: str) -> None:
        self.sent.append(raw)

    async def recv(self) -> str:
        return dump_message(
            HelloAckMessage(
                id=json.loads(self.sent[0])["id"],
                ts=now_ts(),
                payload=HelloAckPayload(
                    session_id=None,
                    connection_id="connection-1",
                    granted_capabilities=["files", "directory_browse"],
                ),
            )
        )

    def __aiter__(self) -> _Socket:
        return self

    async def __anext__(self) -> str:
        await self.closed.wait()
        if self.close_code is not None:
            raise websockets.exceptions.ConnectionClosed(
                rcvd=Close(code=self.close_code, reason=""), sent=None
            )
        raise StopAsyncIteration

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed.set()

    def drop(self, code: int | None = None) -> None:
        """The platform's side closes it, with a close code or without."""
        self.close_code = code
        self.closed.set()


class _Platform:
    """Stands in for the connection to the platform: every connect is a
    socket of its own, kept here."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.sockets: list[_Socket] = []
        platform = self

        class Connect:
            def __init__(self, _url: str, **_options: Any) -> None:
                pass

            async def __aenter__(self) -> _Socket:
                platform.sockets.append(_Socket())
                return platform.sockets[-1]

            async def __aexit__(self, *_error: object) -> None:
                return None

        monkeypatch.setattr(daemon_module, "CredentialBoundConnect", Connect)

    async def connected(self, times: int) -> _Socket:
        await _until(lambda: len(self.sockets) >= times, f"connection {times}")
        return self.sockets[times - 1]


class _SignedIn:
    async def get_access_token(self) -> str:
        return SIGNED_IN_WITH


class _Machine:
    """A machine's daemon with a local state, run as `start` runs it."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.config = _config(tmp_path)
        self.state = DaemonState.open(self.config)
        self.where = self.state.where
        audit = AuditWriter(self.config.audit_log_path, b"a" * 32, machine_id="machine-1")
        self.daemon = ShimDaemon(
            self.config, token_store=_SignedIn(), audit=audit, local_state=self.state
        )
        monkeypatch.setattr(self.daemon, "_backoff_delay", lambda _attempt: 0.01)
        self.task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self.task = asyncio.create_task(self.daemon.run())

    async def says(self, phase: str, why: str | None = None) -> State:
        found: list[State] = []

        def said() -> bool:
            # Read once: on Windows a read can meet the file being replaced.
            read = local_state.read(self.where)
            if read is None or (read.phase, read.why) != (phase, why):
                return False
            found.append(read)
            return True

        await _until(said, f"the state {phase} ({why})")
        return found[-1]

    async def stop(self) -> None:
        assert self.task is not None
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)
        await self.daemon.stop()
        self.state.close("stopped")


@pytest.mark.asyncio
async def test_the_daemon_says_where_its_connection_stands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    platform = _Platform(monkeypatch)
    machine = _Machine(tmp_path, monkeypatch)
    assert _written(machine.where)["phase"] == STARTING
    machine.start()
    try:
        first = await platform.connected(1)
        connected = await machine.says(CONNECTED)
        assert connected.live and connected.signed_in is True
        assert connected.pid == os.getpid()

        # The platform drops it: not connected, and why, until it is again.
        monkeypatch.setattr(
            machine.daemon, "_backoff_delay", lambda _attempt: 3600 if len(platform.sockets) else 0
        )
        first.drop(1011)
        retrying = await machine.says(CONNECTING, "retrying")
        assert local_state.describe(retrying) == "Can't reach AutoGPT right now. Trying again."
    finally:
        await machine.stop()

    last = local_state.read(machine.where)
    assert last is not None and (last.phase, last.why, last.live) == (STOPPED, "stopped", False)
    # Nothing of the sign-in, of a folder or of a chat is in it.
    held = (machine.where / "status.json").read_text(encoding="utf-8")
    for secret in (SIGNED_IN_WITH, "a-folder-of-the-persons", "machine-1", "connection-1"):
        assert secret not in held


@pytest.mark.asyncio
async def test_a_pause_closes_the_connection_and_a_resume_makes_one_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    platform = _Platform(monkeypatch)
    machine = _Machine(tmp_path, monkeypatch)
    chats_stopped: list[bool] = []
    cancel_chats = machine.daemon._cancel_children

    def cancel_children() -> Any:
        chats_stopped.append(machine.daemon._paused)
        return cancel_chats()

    monkeypatch.setattr(machine.daemon, "_cancel_children", cancel_children)

    def no_delay(_attempt: int) -> float:
        raise AssertionError("a pause is no failed connect to wait after")

    monkeypatch.setattr(machine.daemon, "_backoff_delay", no_delay)
    machine.start()
    try:
        first = await platform.connected(1)
        await machine.says(CONNECTED)

        local_state.pause(machine.where)
        paused = await machine.says(PAUSED)
        await asyncio.wait_for(first.closed.wait(), timeout=30)
        assert paused.live and not paused.connected
        assert True in chats_stopped
        assert local_state.describe(paused) == "Paused."
        # It stays so: no connection is made while the pause stands.
        for _tick in range(20):
            await asyncio.sleep(0.01)
        assert len(platform.sockets) == 1

        local_state.resume(machine.where)
        second = await platform.connected(2)
        await machine.says(CONNECTED)
        assert not second.closed.is_set()
    finally:
        await machine.stop()


@pytest.mark.asyncio
async def test_the_state_is_kept_while_a_pause_stops_the_chats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stopping a chat waits for its requests to end, for seconds. The
    state's heartbeat waited with it, and a reader took the daemon for one
    that had hung."""
    platform = _Platform(monkeypatch)
    machine = _Machine(tmp_path, monkeypatch)
    stopping, let_go = asyncio.Event(), asyncio.Event()
    close_chats = machine.daemon._close_and_drain_children

    async def chats_that_take_long_to_stop(cancelled: Any) -> None:
        if machine.daemon._paused:
            stopping.set()
            await let_go.wait()
        await close_chats(cancelled)

    monkeypatch.setattr(machine.daemon, "_close_and_drain_children", chats_that_take_long_to_stop)
    machine.start()
    try:
        await platform.connected(1)
        await machine.says(CONNECTED)

        local_state.pause(machine.where)
        await asyncio.wait_for(stopping.wait(), timeout=30)

        paused = await machine.says(PAUSED)
        assert paused.live and not let_go.is_set()
        # And the heartbeat goes on for as long as the chats take.
        monkeypatch.setattr(local_state, "HEARTBEAT_SECONDS", 0.01)
        first = paused.written_at

        def written_again() -> bool:
            read = local_state.read(machine.where)
            return read is not None and read.written_at > first

        await _until(written_again, "another heartbeat while the chats were stopping")
        assert not let_go.is_set()
    finally:
        let_go.set()
        await machine.stop()


@pytest.mark.asyncio
async def test_no_chat_starts_on_a_paused_computer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An activation that was under way when the pause came started its
    chat after the others had been stopped, and that chat stayed connected
    for as long as the pause lasted."""
    machine = _Machine(tmp_path, monkeypatch)

    async def parked_run(_child: ShimDaemon) -> None:
        await asyncio.Future()

    monkeypatch.setattr(ShimDaemon, "run", parked_run)

    def chat(session_id: str) -> RootBinding:
        return RootBinding(
            session_id=session_id,
            allowed_root=tmp_path,
            fingerprint="0" * 64,
            revision=1,
            root_grant="grant",
        )

    try:
        await machine.daemon._start_child_session(chat("before-the-pause"))

        await machine.daemon._do_as_asked(machine.state, Asked(paused=True, stop=False))
        with pytest.raises(RuntimeError, match="paused"):
            await machine.daemon._start_child_session(chat("as-the-pause-came"))
        assert machine.daemon._pausing is not None
        await asyncio.wait_for(machine.daemon._pausing, timeout=30)

        assert dict(machine.daemon._child_sessions) == {}
    finally:
        await machine.daemon._shutdown_children()
        machine.state.close("stopped")


@pytest.mark.asyncio
async def test_a_request_that_arrives_once_the_pause_is_on_is_not_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The state says paused from the moment the pause is on, and the
    connection takes a while to close. A request that arrived in between,
    a folder listing for the folder chooser, was served by a computer that
    said it was doing nothing. After a resume, requests are served again."""
    machine = _Machine(tmp_path, monkeypatch)
    daemon = machine.daemon
    daemon._semaphore = asyncio.Semaphore(4)
    served: list[str] = []
    closing, closed = asyncio.Event(), asyncio.Event()

    async def handle(msg: Any, **_more: Any) -> Any:
        served.append(msg.id)
        return make_ack(msg.id)

    class _SlowToClose:
        def __init__(self) -> None:
            self.sent: list[Any] = []

        async def send(self, raw: str) -> None:
            self.sent.append(parse_message(raw))

        async def close(self, **_how: Any) -> None:
            closing.set()
            await closed.wait()

    def a_folder_listing(request: str) -> str:
        return dump_message(
            DirectoryListRequestMessage(
                id=request, ts=now_ts(), payload=DirectoryListRequestPayload()
            )
        )

    monkeypatch.setattr(daemon, "_handle", handle)
    connection = _SlowToClose()
    daemon._ws = connection
    try:
        await daemon._do_as_asked(machine.state, Asked(paused=True, stop=False))
        await asyncio.wait_for(closing.wait(), timeout=30)
        assert _written(machine.where)["phase"] == STARTING and daemon._paused
        await machine.state.tick()
        assert _written(machine.where)["phase"] == PAUSED

        await daemon._on_frame(connection, a_folder_listing("while-paused"))
        await daemon._cancel_dispatch_tasks()

        assert served == []
        [refused] = connection.sent
        assert isinstance(refused, ErrorMessage) and refused.id == "while-paused"
        assert refused.payload.code == ErrorCode.SHIM_OVERLOADED
        assert refused.payload.details == {"reason": "paused"}

        await daemon._do_as_asked(machine.state, Asked(paused=False, stop=False))
        await daemon._on_frame(connection, a_folder_listing("after-the-resume"))
        await _until(lambda: served == ["after-the-resume"], "the request was served")
        await _until(lambda: len(connection.sent) == 2, "and answered")
        assert connection.sent[1].id == "after-the-resume"
    finally:
        closed.set()
        assert daemon._pausing is not None
        await asyncio.wait_for(daemon._pausing, timeout=30)
        await daemon._cancel_dispatch_tasks()
        machine.state.close("stopped")


@pytest.mark.asyncio
async def test_a_chat_that_is_open_when_the_pause_comes_is_stopped_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing the connections takes a while. A chat that was open when
    the pause came went on working meanwhile, and took new requests on its
    own connection: a write to a file, on a computer whose state said
    paused. Its work is cancelled the moment the pause is on, and a
    request that still reaches it is refused."""
    machine = _Machine(tmp_path, monkeypatch)
    served: list[str] = []
    closing, closed = asyncio.Event(), asyncio.Event()

    async def parked_run(_child: ShimDaemon) -> None:
        await asyncio.Future()

    async def handle(msg: Any, **_more: Any) -> Any:
        served.append(msg.id)
        return make_ack(msg.id)

    class _Connection:
        def __init__(self) -> None:
            self.sent: list[Any] = []

        async def send(self, raw: str) -> None:
            self.sent.append(parse_message(raw))

        async def close(self, **_how: Any) -> None:
            closing.set()
            await closed.wait()

    def a_request(request: str) -> str:
        return dump_message(
            DirectoryListRequestMessage(
                id=request, ts=now_ts(), payload=DirectoryListRequestPayload()
            )
        )

    monkeypatch.setattr(ShimDaemon, "run", parked_run)
    machine.daemon._ws = _Connection()
    try:
        await machine.daemon._start_child_session(
            RootBinding(
                session_id="open-when-the-pause-came",
                allowed_root=tmp_path,
                fingerprint="0" * 64,
                revision=1,
                root_grant="grant",
            )
        )
        open_chat = machine.daemon._child_sessions["open-when-the-pause-came"]
        chat = open_chat.daemon
        chat._semaphore = asyncio.Semaphore(4)
        monkeypatch.setattr(chat, "_handle", handle)
        under_way = asyncio.ensure_future(asyncio.sleep(3600))
        chat._dispatch_tasks.add(under_way)
        its_connection = _Connection()

        await machine.daemon._do_as_asked(machine.state, Asked(paused=True, stop=False))

        # Before any connection has closed: the chat takes no more work, and
        # what it was doing is cancelled.
        assert not closed.is_set()
        assert chat._running is False
        assert open_chat.task.cancelling() or open_chat.task.cancelled()
        assert under_way.cancelling() or under_way.cancelled()
        await chat._on_frame(its_connection, a_request("while-paused"))
        await chat._cancel_dispatch_tasks()

        assert served == []
        [refused] = its_connection.sent
        assert isinstance(refused, ErrorMessage) and refused.id == "while-paused"
        assert refused.payload.code == ErrorCode.SHIM_OVERLOADED
        assert refused.payload.details == {"reason": "paused"}
    finally:
        closed.set()
        assert machine.daemon._pausing is not None
        await asyncio.wait_for(machine.daemon._pausing, timeout=30)
        await machine.daemon._shutdown_children()
        machine.state.close("stopped")


@pytest.mark.asyncio
async def test_a_resume_while_the_connection_closes_leaves_the_new_chats_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pause stops the chats there were when it came, and goes on
    closing their connections for a while. Resumed meanwhile, the computer
    gets new chats on its new connection, and those are none of the
    pause's to close."""
    machine = _Machine(tmp_path, monkeypatch)
    closing, closed = asyncio.Event(), asyncio.Event()

    async def parked_run(_child: ShimDaemon) -> None:
        await asyncio.Future()

    class _SlowToClose:
        async def close(self, **_how: Any) -> None:
            closing.set()
            await closed.wait()

    def chat(session_id: str) -> RootBinding:
        return RootBinding(
            session_id=session_id,
            allowed_root=tmp_path,
            fingerprint="0" * 64,
            revision=1,
            root_grant="grant",
        )

    monkeypatch.setattr(ShimDaemon, "run", parked_run)
    machine.daemon._ws = _SlowToClose()
    try:
        await machine.daemon._start_child_session(chat("before-the-pause"))
        await machine.daemon._do_as_asked(machine.state, Asked(paused=True, stop=False))
        await asyncio.wait_for(closing.wait(), timeout=30)
        await machine.daemon._do_as_asked(machine.state, Asked(paused=False, stop=False))
        await machine.daemon._start_child_session(chat("after-the-resume"))
        closed.set()
        assert machine.daemon._pausing is not None
        await asyncio.wait_for(machine.daemon._pausing, timeout=30)

        assert list(machine.daemon._child_sessions) == ["after-the-resume"]
        assert not machine.daemon._child_sessions["after-the-resume"].task.done()
    finally:
        closed.set()
        await machine.daemon._shutdown_children()
        machine.state.close("stopped")


@pytest.mark.asyncio
async def test_a_pause_that_is_still_closing_leaves_the_next_sessions_requests_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pause goes on closing connections for a while. Resumed
    meanwhile, the computer serves requests on its new connection, and the
    pause's own clean-up, when it got there, forgot them and their counts
    with the ones it had cancelled."""
    machine = _Machine(tmp_path, monkeypatch)
    daemon = machine.daemon
    closing, closed = asyncio.Event(), asyncio.Event()

    class _SlowToClose:
        async def close(self, **_how: Any) -> None:
            closing.set()
            await closed.wait()

    daemon._ws = _SlowToClose()
    under_way = asyncio.ensure_future(asyncio.sleep(3600))
    daemon._dispatch_tasks.add(under_way)
    its_request: asyncio.Future[None] | None = None
    try:
        await daemon._do_as_asked(machine.state, Asked(paused=True, stop=False))
        await asyncio.wait_for(closing.wait(), timeout=30)
        # Cancelled the moment the pause was on.
        assert under_way.cancelling() or under_way.cancelled()

        await daemon._do_as_asked(machine.state, Asked(paused=False, stop=False))
        # The session a resume starts, with a request of its own under way.
        daemon._dispatch_tasks.clear()
        its_request = asyncio.ensure_future(asyncio.sleep(3600))
        daemon._dispatch_tasks.add(its_request)  # type: ignore[arg-type]
        daemon._in_flight = 1
        closed.set()
        assert daemon._pausing is not None
        await asyncio.wait_for(daemon._pausing, timeout=30)

        assert its_request in daemon._dispatch_tasks
        assert daemon._in_flight == 1
        assert not its_request.cancelled() and not its_request.cancelling()
    finally:
        closed.set()
        for task in (under_way, its_request):
            if task is not None:
                task.cancel()
        machine.state.close("stopped")


@pytest.mark.asyncio
async def test_a_resume_connects_now_and_not_when_an_old_delay_runs_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    platform = _Platform(monkeypatch)
    machine = _Machine(tmp_path, monkeypatch)
    machine.start()
    try:
        first = await platform.connected(1)
        await machine.says(CONNECTED)
        # The platform is away, and the next try is an hour off.
        monkeypatch.setattr(machine.daemon, "_backoff_delay", lambda _attempt: 3600)
        first.drop(1011)
        await machine.says(CONNECTING, "retrying")

        local_state.pause(machine.where)
        await machine.says(PAUSED)
        local_state.resume(machine.where)

        await platform.connected(2)
        await machine.says(CONNECTED)
    finally:
        await machine.stop()


@pytest.mark.asyncio
async def test_a_pause_outlasts_the_daemon_and_whatever_asked_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Paused, then stopped and started again, twice: no connection is made
    until the pause is taken away, by a program that never saw it set."""
    platform = _Platform(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["autogpt-shim", "pause"])
    monkeypatch.setattr(cli, "_build_config", lambda _args: _config(tmp_path))
    cli.main()

    for _restart in range(2):
        machine = _Machine(tmp_path, monkeypatch)
        machine.start()
        try:
            started_paused = await machine.says(PAUSED)
            assert started_paused.live
            for _tick in range(20):
                await asyncio.sleep(0.01)
            assert platform.sockets == []
        finally:
            await machine.stop()
        assert local_state.is_paused(machine.where)

    machine = _Machine(tmp_path, monkeypatch)
    machine.start()
    try:
        await machine.says(PAUSED)
        monkeypatch.setattr(sys, "argv", ["autogpt-shim", "resume"])
        cli.main()
        await platform.connected(1)
        await machine.says(CONNECTED)
    finally:
        await machine.stop()


@pytest.mark.asyncio
async def test_a_connection_being_made_when_the_pause_comes_is_closed_unused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    machine = _Machine(tmp_path, monkeypatch)
    machine.daemon._paused = True
    socket = _Socket()

    try:
        # Within a time limit: used, the connection would be read until it closed.
        await asyncio.wait_for(machine.daemon._run_session(socket), timeout=30)
    finally:
        machine.state.close("stopped")

    assert socket.sent == [] and machine.daemon._ws is None


@pytest.mark.asyncio
async def test_a_stop_asked_of_the_daemon_ends_it_as_its_signal_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows has no signal a daemon can end cleanly on, so a stop is
    asked for through the daemon's own folder. `start` handles the cancel
    as it does SIGTERM's."""
    platform = _Platform(monkeypatch)
    machine = _Machine(tmp_path, monkeypatch)
    machine.start()
    try:
        await platform.connected(1)
        await machine.says(CONNECTED)

        # Asked of another process: not this daemon's to take.
        local_state.ask_to_stop(machine.where, os.getpid() + 1)
        for _tick in range(20):
            await asyncio.sleep(0.01)
        assert machine.task is not None and not machine.task.done()
        assert (machine.where / "stop").exists()

        local_state.ask_to_stop(machine.where, os.getpid())
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(machine.task, timeout=30)
        assert not (machine.where / "stop").exists()
    finally:
        await machine.stop()


@pytest.mark.asyncio
async def test_a_stop_asked_for_again_doesnt_cut_the_daemons_clean_up_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two things can each ask the same daemon to stop. The second request
    came while the run was ending, and cancelled it again in the middle of
    stopping the chats and writing the audit log's last record."""
    platform = _Platform(monkeypatch)
    machine = _Machine(tmp_path, monkeypatch)
    cleaned_up: list[bool] = []
    close_commands = machine.daemon._command_handler.close

    async def a_clean_up_that_takes_a_while() -> None:
        local_state.ask_to_stop(machine.where, os.getpid())
        await _until(lambda: not (machine.where / "stop").exists(), "the second stop was seen")
        await asyncio.sleep(0.05)
        await close_commands()
        cleaned_up.append(True)

    monkeypatch.setattr(machine.daemon._command_handler, "close", a_clean_up_that_takes_a_while)
    machine.start()
    assert machine.task is not None
    try:
        await platform.connected(1)
        await machine.says(CONNECTED)

        local_state.ask_to_stop(machine.where, os.getpid())
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(machine.task, timeout=30)

        assert cleaned_up == [True]
    finally:
        await machine.stop()


@pytest.mark.asyncio
async def test_a_stop_asked_for_while_a_signal_ends_the_daemon_leaves_its_session_to_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A signal ends the run by cancelling it, and the run says it is
    ending only once its session has let its requests end. A stop asked
    for in between cancelled the run again, in the middle of that."""
    platform = _Platform(monkeypatch)
    machine = _Machine(tmp_path, monkeypatch)
    let_end: list[bool] = []
    drain = machine.daemon._drain_dispatch_tasks

    async def requests_that_take_a_while_to_end(tasks: tuple[asyncio.Task[None], ...]) -> None:
        if machine.task is not None and machine.task.cancelling():
            local_state.ask_to_stop(machine.where, os.getpid())
            await _until(lambda: not (machine.where / "stop").exists(), "the stop was seen")
            await asyncio.sleep(0.05)
            await drain(tasks)
            let_end.append(True)
            return
        await drain(tasks)

    monkeypatch.setattr(machine.daemon, "_drain_dispatch_tasks", requests_that_take_a_while_to_end)
    machine.start()
    assert machine.task is not None
    try:
        await platform.connected(1)
        await machine.says(CONNECTED)

        # As the signal's handler does.
        machine.task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(machine.task, timeout=30)

        assert let_end and all(let_end)
    finally:
        await machine.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("ends_with", [OSError("the connection closed"), None])
async def test_a_resume_while_the_session_closes_connects_without_the_old_delay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ends_with: Exception | None
) -> None:
    """Paused and resumed while its session was still closing, the daemon
    came to the wait before its next connect with the resume already
    past, forgot it there, and waited the delay out. It also counted the
    session as a failed connect, and worked out a delay after it."""
    _Platform(monkeypatch)
    machine = _Machine(tmp_path, monkeypatch)
    in_session, let_close, connected_again = asyncio.Event(), asyncio.Event(), asyncio.Event()
    sessions = 0

    async def session() -> None:
        nonlocal sessions
        sessions += 1
        if sessions == 1:
            in_session.set()
            await let_close.wait()
            if ends_with is not None:
                raise ends_with
            return
        connected_again.set()
        await asyncio.Future()

    monkeypatch.setattr(machine.daemon, "_session", session)
    # The next try is an hour off.
    delays_worked_out: list[int] = []

    def an_hour(attempt: int) -> float:
        delays_worked_out.append(attempt)
        return 3600

    monkeypatch.setattr(machine.daemon, "_backoff_delay", an_hour)
    said: list[str | None] = []
    report = machine.daemon._report

    def reported(phase: str | None = None, **more: Any) -> None:
        said.append(more.get("why"))
        report(phase, **more)

    monkeypatch.setattr(machine.daemon, "_report", reported)
    machine.start()
    try:
        await asyncio.wait_for(in_session.wait(), timeout=30)
        await machine.daemon._do_as_asked(machine.state, Asked(paused=True, stop=False))
        await machine.daemon._do_as_asked(machine.state, Asked(paused=False, stop=False))
        let_close.set()

        await asyncio.wait_for(connected_again.wait(), timeout=30)
        # And it was never said to be out of reach: it was resumed.
        assert "retrying" not in said
        # A session closed for a pause is no failed connect.
        assert delays_worked_out == []
    finally:
        await machine.stop()


def test_a_stop_asked_of_an_earlier_daemon_is_not_the_next_ones(tmp_path: Path) -> None:
    config = _config(tmp_path)
    local_state.ask_to_stop(local_state.folder(config), os.getpid())

    state = DaemonState.open(config)
    try:
        # Gone when the next daemon opens its state, before its first look:
        # with the same process ID as the earlier one, that look would end it.
        assert not (state.where / "stop").exists()
    finally:
        state.close("stopped")

    assert not (state.where / "stop").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reason", "why"), [("another_shim_connected", "replaced"), ("user_revoked", "revoked")]
)
async def test_a_revoked_connection_ends_with_its_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: str, why: str
) -> None:
    machine = _Machine(tmp_path, monkeypatch)
    try:
        await machine.daemon._handle_session_revoked(
            _Socket(),
            SessionRevokedMessage(
                id="revoked", ts=now_ts(), payload=SessionRevokedPayload(reason=reason)
            ),
        )

        assert machine.daemon.ended_why == why
    finally:
        machine.state.close(why)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "why"), [(4426, "outdated"), (4427, "replaced"), (4428, "revoked")]
)
async def test_a_fatal_close_ends_start_with_its_reason_as_the_last_word(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int, why: str
) -> None:
    platform = _Platform(monkeypatch)
    machine = _Machine(tmp_path, monkeypatch)
    machine.start()
    assert machine.task is not None
    try:
        (await platform.connected(1)).drop(code)
        await asyncio.wait_for(machine.task, timeout=30)
        assert machine.daemon.ended_why == why
    finally:
        await machine.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "why"), [(4426, "outdated"), (4427, "replaced"), (4428, "revoked")]
)
async def test_a_fatal_close_before_the_platforms_answer_ends_start_with_its_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int, why: str
) -> None:
    """Closed for good while the daemon waited for the answer to its HELLO:
    it didn't connect again, and said no more than that it had ended."""
    _Platform(monkeypatch)

    async def closed_before_it_answers(_socket: _Socket) -> str:
        raise websockets.exceptions.ConnectionClosed(rcvd=Close(code=code, reason=""), sent=None)

    monkeypatch.setattr(_Socket, "recv", closed_before_it_answers)
    machine = _Machine(tmp_path, monkeypatch)
    machine.start()
    assert machine.task is not None
    try:
        await asyncio.wait_for(machine.task, timeout=30)
        assert machine.daemon.ended_why == why
    finally:
        await machine.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [None, 1011], ids=["closed cleanly", "dropped"])
async def test_the_state_stops_saying_connected_as_soon_as_the_connection_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int | None
) -> None:
    """A connection that ended is not the state until what it was doing has
    been waited for, which takes seconds with requests under way. `status`
    and the tray went on saying the computer was connected meanwhile."""
    platform = _Platform(monkeypatch)
    machine = _Machine(tmp_path, monkeypatch)
    monkeypatch.setattr(daemon_module, "TICK_SECONDS", 0.01)
    waiting, let_end = asyncio.Event(), asyncio.Event()
    drain = machine.daemon._drain_dispatch_tasks

    async def requests_that_take_a_while_to_end(tasks: tuple[asyncio.Task[None], ...]) -> None:
        waiting.set()
        await let_end.wait()
        await drain(tasks)

    monkeypatch.setattr(machine.daemon, "_drain_dispatch_tasks", requests_that_take_a_while_to_end)
    machine.start()
    try:
        socket = await platform.connected(1)
        await machine.says(CONNECTED)

        socket.drop(code)
        await asyncio.wait_for(waiting.wait(), timeout=30)

        # Its requests are still being waited for, and it is not connected.
        assert (await machine.says(CONNECTING)).live
        let_end.set()
        await platform.connected(2)
        await machine.says(CONNECTED)
    finally:
        let_end.set()
        await machine.stop()


@pytest.mark.asyncio
async def test_a_connection_ended_for_good_says_why_before_its_work_has_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    platform = _Platform(monkeypatch)
    machine = _Machine(tmp_path, monkeypatch)
    monkeypatch.setattr(daemon_module, "TICK_SECONDS", 0.01)
    writing, let_end = asyncio.Event(), asyncio.Event()

    async def a_record_that_takes_a_while(**_what: Any) -> None:
        writing.set()
        await let_end.wait()

    monkeypatch.setattr(machine.daemon, "_audit_session_revoked", a_record_that_takes_a_while)
    machine.start()
    assert machine.task is not None
    try:
        socket = await platform.connected(1)
        await machine.says(CONNECTED)

        socket.drop(4428)
        await asyncio.wait_for(writing.wait(), timeout=30)

        ended = await machine.says(STOPPED, "revoked")
        assert ended.signed_in is False and not machine.task.done()
        let_end.set()
        await asyncio.wait_for(machine.task, timeout=30)
    finally:
        let_end.set()
        await machine.stop()


@pytest.mark.asyncio
async def test_a_connection_revoked_by_a_frame_says_why_before_its_work_has_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As for a close code that ends the connection for good. The frame's
    own path waited for the record and for the work first, and the tray
    showed a connected computer, with Sign out, meanwhile."""
    machine = _Machine(tmp_path, monkeypatch)
    machine.state.set(CONNECTED, signed_in=True)
    writing, let_end = asyncio.Event(), asyncio.Event()

    async def a_record_that_takes_a_while(**_what: Any) -> None:
        writing.set()
        await let_end.wait()

    monkeypatch.setattr(machine.daemon, "_audit_session_revoked", a_record_that_takes_a_while)
    revoked = asyncio.ensure_future(
        machine.daemon._handle_session_revoked(
            _Socket(),
            SessionRevokedMessage(
                id="revoked", ts=now_ts(), payload=SessionRevokedPayload(reason="user_revoked")
            ),
        )
    )
    try:
        await asyncio.wait_for(writing.wait(), timeout=30)

        said = machine.state._fields
        assert (said["phase"], said["why"], said["signed_in"]) == (STOPPED, "revoked", False)
        assert not revoked.done()
    finally:
        let_end.set()
        await asyncio.wait_for(revoked, timeout=30)
        machine.state.close("revoked")


@pytest.mark.asyncio
async def test_a_chat_activated_after_a_resume_finds_none_that_the_pause_is_still_closing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resumed computer says HELLO while the pause is still closing the
    chats it cancelled. One of those, its connection slow to close, was
    still among the machine's chats and looked as if it ran: an activation
    for its session answered that the chat was active, and started none.
    The pause's chats are its own from the moment it cancels them, and a
    chat that is to start waits until they have gone."""
    machine = _Machine(tmp_path, monkeypatch)
    closing, closed, let_end = asyncio.Event(), asyncio.Event(), asyncio.Event()
    ran: list[ShimDaemon] = []

    async def a_chat_that_takes_a_while_to_end(child: ShimDaemon) -> None:
        ran.append(child)
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            # Cancelled, and not done: its records are still being written.
            while not let_end.is_set():
                try:
                    await let_end.wait()
                except asyncio.CancelledError:
                    continue
            raise

    class _SlowToClose:
        async def close(self, **_how: Any) -> None:
            closing.set()
            await closed.wait()

    binding = RootBinding(
        session_id="chat-1",
        allowed_root=tmp_path,
        fingerprint="0" * 64,
        revision=1,
        root_grant="grant",
    )
    monkeypatch.setattr(ShimDaemon, "run", a_chat_that_takes_a_while_to_end)
    machine.daemon._ws = _Socket()
    again: asyncio.Future[None] | None = None
    try:
        await machine.daemon._start_child_session(binding)
        await _until(lambda: len(ran) == 1, "the chat runs")
        before = machine.daemon._child_sessions["chat-1"]
        before.daemon._ws = _SlowToClose()
        await machine.daemon._do_as_asked(machine.state, Asked(paused=True, stop=False))
        await asyncio.wait_for(closing.wait(), timeout=30)
        await machine.daemon._do_as_asked(machine.state, Asked(paused=False, stop=False))

        # What an activation looks for: no chat for the session, though
        # the cancelled one hasn't ended, so it starts one. Not beside that
        # one, whose connection is still closing: nothing holds the chats'
        # lock yet.
        assert not before.task.done() and not machine.daemon._children_lock.locked()
        assert "chat-1" not in machine.daemon._child_sessions
        again = asyncio.ensure_future(machine.daemon._start_child_session(binding))
        for _wait in range(20):
            await asyncio.sleep(0.01)
        assert not again.done() and len(ran) == 1

        closed.set()
        let_end.set()
        await asyncio.wait_for(again, timeout=30)
        await _until(lambda: len(ran) == 2, "the chat runs again")
        after = machine.daemon._child_sessions["chat-1"]
        assert after is not before and before.task.done() and not after.task.done()
    finally:
        closed.set()
        let_end.set()
        if again is not None:
            await asyncio.gather(again, return_exceptions=True)
        await machine.daemon._shutdown_children()
        machine.state.close("stopped")


@pytest.mark.asyncio
@pytest.mark.parametrize("its_task", ["_status_ticker", "_child_reaper"])
async def test_a_stop_that_lands_while_a_session_closes_is_not_taken_for_its_tasks_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, its_task: str
) -> None:
    """A session that ends cancels its own tasks and waits for each. A stop
    of the daemon that landed during such a wait was caught there with the
    task's cancel: the daemon went on, connected again, or, paused, waited
    for a resume that nothing sent. On a Windows test job that was a test
    that never ended; on a computer, a daemon that ignored its stop."""
    machine = _Machine(tmp_path, monkeypatch)
    ending, let_end = asyncio.Event(), asyncio.Event()

    async def a_task_that_takes_a_moment_to_end(_ws: Any) -> None:
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            ending.set()
            while not let_end.is_set():
                try:
                    await let_end.wait()
                except asyncio.CancelledError:
                    continue
            raise

    monkeypatch.setattr(machine.daemon, its_task, a_task_that_takes_a_moment_to_end)
    records: list[str] = []
    assert machine.daemon.audit is not None

    async def a_record(reason: str) -> None:
        records.append(reason)

    monkeypatch.setattr(machine.daemon.audit, "ws_disconnected", a_record)
    socket = _Socket()
    session = asyncio.ensure_future(machine.daemon._run_session(socket))
    try:
        await _until(lambda: machine.daemon._child_reaper_task is not None, "the session is up")
        its_own = [machine.daemon._status_task, machine.daemon._child_reaper_task]
        socket.drop()
        await asyncio.wait_for(ending.wait(), timeout=30)

        session.cancel()
        let_end.set()
        await asyncio.gather(session, return_exceptions=True)

        assert session.cancelled()
        # The stop is the daemon's, and it leaves the session ended all the
        # same: none of its tasks running, no connection, and its record.
        await asyncio.gather(
            *(task for task in its_own if task is not None), return_exceptions=True
        )
        assert all(task is not None and task.done() for task in its_own)
        assert machine.daemon._ws is None and machine.daemon._session_started_at is None
        assert records == ["clean_exit"]
    finally:
        let_end.set()
        await asyncio.gather(session, return_exceptions=True)
        machine.state.close("stopped")


@pytest.mark.asyncio
async def test_a_stop_waits_for_the_chats_a_pause_is_still_closing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pause's chats are its own, and no longer among the machine's. A
    stop waits for the machine's chats before it closes what the chats
    share and writes that the daemon has stopped: it didn't wait for the
    pause's, whose connections were still closing and whose work could
    still be ending."""
    machine = _Machine(tmp_path, monkeypatch)
    closing, closed, let_end = asyncio.Event(), asyncio.Event(), asyncio.Event()
    running = asyncio.Event()

    async def a_chat_that_takes_a_while_to_end(_child: ShimDaemon) -> None:
        running.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            while not let_end.is_set():
                try:
                    await let_end.wait()
                except asyncio.CancelledError:
                    continue
            raise

    class _SlowToClose:
        async def close(self, **_how: Any) -> None:
            closing.set()
            await closed.wait()

    binding = RootBinding(
        session_id="chat-1",
        allowed_root=tmp_path,
        fingerprint="0" * 64,
        revision=1,
        root_grant="grant",
    )
    monkeypatch.setattr(ShimDaemon, "run", a_chat_that_takes_a_while_to_end)
    machine.daemon._ws = _Socket()
    stopping: asyncio.Future[None] | None = None
    try:
        await machine.daemon._start_child_session(binding)
        await asyncio.wait_for(running.wait(), timeout=30)
        chat = machine.daemon._child_sessions["chat-1"]
        chat.daemon._ws = _SlowToClose()
        await machine.daemon._do_as_asked(machine.state, Asked(paused=True, stop=False))
        await asyncio.wait_for(closing.wait(), timeout=30)

        stopping = asyncio.ensure_future(machine.daemon._shutdown_children())
        for _wait in range(20):
            await asyncio.sleep(0.01)
        assert not stopping.done() and not chat.task.done()

        # Paused again after a resume, with that chat still ending: the
        # second pause, which has no chats of its own, stands for it too.
        await machine.daemon._do_as_asked(machine.state, Asked(paused=False, stop=False))
        await machine.daemon._do_as_asked(machine.state, Asked(paused=True, stop=False))
        for _wait in range(20):
            await asyncio.sleep(0.01)
        ending = machine.daemon._paused_chats_ending
        assert ending is not None and not ending.done() and not stopping.done()

        closed.set()
        let_end.set()
        await asyncio.wait_for(stopping, timeout=30)
        assert chat.task.done()
    finally:
        closed.set()
        let_end.set()
        if stopping is not None:
            await asyncio.gather(stopping, return_exceptions=True)
        machine.state.close("stopped")


@pytest.mark.asyncio
async def test_a_resumed_computer_says_hello_before_the_paused_chats_have_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pause cancels the chats and waits for them in a task of its own,
    holding the chats' lock. The connection a resume makes stopped "the
    last connection's chats" before its HELLO, and waited for that lock:
    the computer said nothing to the platform until the last paused chat
    had ended, records and all."""
    machine = _Machine(tmp_path, monkeypatch)
    running, let_end = asyncio.Event(), asyncio.Event()

    async def a_chat_that_takes_a_while_to_end(_child: ShimDaemon) -> None:
        running.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            # Its records are still being written, however often it is told.
            while not let_end.is_set():
                try:
                    await let_end.wait()
                except asyncio.CancelledError:
                    continue
            raise

    monkeypatch.setattr(ShimDaemon, "run", a_chat_that_takes_a_while_to_end)
    machine.daemon._ws = _Socket()
    binding = RootBinding(
        session_id="open-when-the-pause-came",
        allowed_root=tmp_path,
        fingerprint="0" * 64,
        revision=1,
        root_grant="grant",
    )
    socket = _Socket()
    session: asyncio.Future[None] | None = None
    try:
        await machine.daemon._start_child_session(binding)
        await asyncio.wait_for(running.wait(), timeout=30)
        await machine.daemon._do_as_asked(machine.state, Asked(paused=True, stop=False))
        await _until(machine.daemon._children_lock.locked, "the pause waits for its chats")
        await machine.daemon._do_as_asked(machine.state, Asked(paused=False, stop=False))

        session = asyncio.ensure_future(machine.daemon._run_session(socket))
        await _until(lambda: bool(socket.sent), "the new connection's HELLO")

        assert json.loads(socket.sent[0])["type"] == "HELLO"
        assert machine.daemon._pausing is not None and not machine.daemon._pausing.done()
    finally:
        let_end.set()
        socket.drop()
        if session is not None:
            await asyncio.gather(session, return_exceptions=True)
        if machine.daemon._pausing is not None:
            await asyncio.wait_for(machine.daemon._pausing, timeout=30)
        machine.state.close("stopped")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("paused_at", "connects", "lookups"),
    [("the first look-up", 0, 1), ("the refused attempt", 1, 1), ("the refresh", 1, 2)],
)
async def test_a_pause_that_comes_before_a_connection_attempt_makes_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, paused_at: str, connects: int, lookups: int
) -> None:
    """The pause was looked at once the connection was up. One that came
    while the sign-in was looked up, or while a refused attempt was being
    answered, still had a connection made for it, signed in and closed
    unused, and a refused one a refresh of the sign-in besides."""
    machine = _Machine(tmp_path, monkeypatch)
    made = looked_up = 0

    def pause_at(here: str) -> None:
        if here == paused_at:
            machine.daemon._paused = True

    class RefusedOnce:
        def __init__(self, _url: str, **_options: Any) -> None:
            pass

        async def __aenter__(self) -> _Socket:
            nonlocal made
            made += 1
            if made == 1:
                pause_at("the refused attempt")
                raise websockets.exceptions.InvalidStatus(
                    SimpleNamespace(status_code=401)  # type: ignore[arg-type]
                )
            return _Socket()

        async def __aexit__(self, *_error: object) -> None:
            return None

    async def look_up(**_how: Any) -> str:
        nonlocal looked_up
        looked_up += 1
        pause_at("the first look-up" if looked_up == 1 else "the refresh")
        return SIGNED_IN_WITH

    monkeypatch.setattr(daemon_module, "CredentialBoundConnect", RefusedOnce)
    monkeypatch.setattr(machine.daemon, "_get_access_token", look_up)
    try:
        # It returns: a pause is no failed sign-in, and nothing is read.
        await asyncio.wait_for(machine.daemon._session(), timeout=30)
    finally:
        machine.state.close("stopped")

    assert (made, looked_up) == (connects, lookups)


@pytest.mark.asyncio
async def test_a_daemon_that_can_never_tell_whether_it_is_paused_connects_all_the_same(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The looks before the first connect are a few, not without end. A
    folder that can't be read holds no pause anything could have set or
    could take away, and a computer kept unconnected for it would be of no
    use until someone found out why. It connects, and takes a pause at the
    first look that can tell."""
    platform = _Platform(monkeypatch)
    machine = _Machine(tmp_path, monkeypatch)
    monkeypatch.setattr(daemon_module, "TICK_SECONDS", 0.01)
    look = Path.stat
    unreadable = True

    def a_folder_that_cant_be_read(self: Path, **how: Any) -> os.stat_result:
        if unreadable and self.name == "paused":
            raise OSError(5, "Input/output error")
        return look(self, **how)

    looks = 0
    tick = machine.state.tick

    async def counted() -> Asked:
        nonlocal looks
        looks += 1
        return await tick()

    looked_before_it_went_on: list[int] = []
    do_as_asked = machine.daemon._do_as_asked

    async def what_it_went_by(state: DaemonState, asked: Asked) -> None:
        looked_before_it_went_on.append(looks)
        await do_as_asked(state, asked)

    monkeypatch.setattr(Path, "stat", a_folder_that_cant_be_read)
    monkeypatch.setattr(machine.state, "tick", counted)
    monkeypatch.setattr(machine.daemon, "_do_as_asked", what_it_went_by)
    machine.start()
    try:
        await platform.connected(1)
        await machine.says(CONNECTED)
        assert looked_before_it_went_on[0] == 1 + FIRST_LOOKS

        local_state.pause(machine.where)
        unreadable = False
        await machine.says(PAUSED)
    finally:
        await machine.stop()


class _Ends:
    """A daemon for `start` to run, which ends as told."""

    ended_why: str | None = None
    error: BaseException | None = None

    def __init__(self, **_kwargs: object) -> None:
        pass

    async def run(self) -> None:
        if self.error is not None:
            raise self.error

    async def stop(self) -> None:
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "ended_why", "status", "why"),
    [
        (NoSignInError("no credentials"), None, 77, "signed_out"),
        (DaemonAuthenticationError("denied (HTTP 403)"), None, 77, "refused"),
        (DaemonPreflightError("the keychain is locked", transient=True), None, 75, "waiting"),
        (DaemonPreflightError("a preview is on", permanent=True), None, 78, "setting"),
        (asyncio.CancelledError(), None, 0, "stopped"),
        (None, "replaced", 0, "replaced"),
        (None, None, 0, "ended"),
    ],
)
async def test_starts_last_word_says_why_it_stopped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException | None,
    ended_why: str | None,
    status: int,
    why: str,
) -> None:
    monkeypatch.setattr(_Ends, "error", error)
    monkeypatch.setattr(_Ends, "ended_why", ended_why)
    monkeypatch.setattr(daemon_module, "ShimDaemon", _Ends)
    monkeypatch.setattr("autogpt_local_executor.auth.KeychainTokenStore", lambda _config: object())
    config = _config(tmp_path)

    assert await cli._cmd_start(config) == status

    last = local_state.read(local_state.folder(config))
    assert last is not None and (last.phase, last.why, last.live) == (STOPPED, why, False)
    # And the lock is let go: the next start is no second daemon.
    DaemonState.open(config).close("stopped")


@pytest.mark.asyncio
@pytest.mark.parametrize("its_last_word_is_written", [True, False])
async def test_a_start_that_stopped_for_an_ask_says_yes_by_what_it_ends_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, its_last_word_is_written: bool
) -> None:
    """The daemon's yes to an ask to stop if nothing is using the computer
    was in its last word alone, which a folder that stalls or a full disk
    keeps from being written: its asker then had a daemon that had stopped
    and no word of why. `start` ends with a code of its own for it, whether
    or not the word was written, and with 0 for any other stop."""
    from autogpt_local_executor import supervise

    class SaysYes(_Ends):
        def __init__(self, **given: Any) -> None:
            self.state = given["local_state"]

        async def run(self) -> None:
            self.state.accept(local_state.IdleStop(quiet=300.0, by=time.time() + 10, id="an-ask"))
            raise asyncio.CancelledError

    monkeypatch.setattr(daemon_module, "ShimDaemon", SaysYes)
    monkeypatch.setattr("autogpt_local_executor.auth.KeychainTokenStore", lambda _config: object())
    config = _config(tmp_path)
    if not its_last_word_is_written:
        write = local_state.write_file

        def a_folder_that_takes_no_last_word(path: Path, data: bytes) -> None:
            if path.name == "status.json" and b'"stopped"' in data:
                raise OSError(28, "No space left on device")
            write(path, data)

        monkeypatch.setattr(local_state, "write_file", a_folder_that_takes_no_last_word)

    assert await cli._cmd_start(config) == supervise.IDLE_STOP

    last = local_state.read(local_state.folder(config))
    assert last is not None
    if its_last_word_is_written:
        assert (last.phase, last.why, last.answered) == (STOPPED, local_state.IDLE, "an-ask")
    else:
        assert last.phase != STOPPED
    assert supervise.IDLE_STOP not in supervise.STOP_CODES


@pytest.mark.asyncio
async def test_a_start_that_crashes_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_Ends, "error", RuntimeError("a bug"))
    monkeypatch.setattr(daemon_module, "ShimDaemon", _Ends)
    monkeypatch.setattr("autogpt_local_executor.auth.KeychainTokenStore", lambda _config: object())
    config = _config(tmp_path)

    with pytest.raises(RuntimeError):
        await cli._cmd_start(config)

    last = local_state.read(local_state.folder(config))
    assert last is not None and last.why == "crashed"
    assert local_state.describe(last) == "Stopped unexpectedly. The logs say why."


# ── A chat using the computer ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_chats_request_is_the_computer_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    machine = _Machine(tmp_path, monkeypatch)
    machine.state.set(CONNECTED)

    async def parked_run(_child: ShimDaemon) -> None:
        await asyncio.Future()

    monkeypatch.setattr(ShimDaemon, "run", parked_run)
    binding = RootBinding(
        session_id="session-1",
        allowed_root=tmp_path,
        fingerprint="0" * 64,
        revision=1,
        root_grant="grant",
    )
    seen: list[bool] = []

    async def in_use() -> bool:
        await machine.state.tick()
        read = local_state.read(machine.where)
        assert read is not None
        return read.in_use(time.time())

    async def handle(msg: Any, **_more: Any) -> Any:
        seen.append(await in_use())
        return make_ack(msg.id)

    try:
        await machine.daemon._start_child_session(binding)
        chat = machine.daemon._child_sessions["session-1"].daemon
        chat._semaphore = asyncio.Semaphore(1)
        monkeypatch.setattr(chat, "_handle", handle)
        assert not await in_use()

        await chat._dispatch(
            _Socket(),
            FileStatMessage(id="stat", ts=now_ts(), payload=FileStatPayload(path="a")),
        )

        assert seen == [True]
        assert machine.state._working == 0
        # The machine's own requests (a folder being chosen) are no chat's.
        assert machine.daemon._chat_work is None
    finally:
        await machine.daemon._shutdown_children()
        machine.state.close("stopped")


# ── A stop that is asked for only if nothing is using the computer ───────────


QUIET = 300.0


def _a_chat(tmp_path: Path, session_id: str = "session-1") -> RootBinding:
    return RootBinding(
        session_id=session_id,
        allowed_root=tmp_path,
        fingerprint="0" * 64,
        revision=1,
        root_grant="grant",
    )


def _a_request(request: str) -> str:
    return dump_message(
        DirectoryListRequestMessage(id=request, ts=now_ts(), payload=DirectoryListRequestPayload())
    )


class _Takes:
    """A connection that keeps what is sent on it."""

    def __init__(self) -> None:
        self.sent: list[Any] = []

    async def send(self, raw: str) -> None:
        self.sent.append(parse_message(raw))

    async def close(self, **_how: Any) -> None:
        return None


RUN = "0123456789abcdef"


def test_a_stop_if_idle_is_taken_once_by_the_run_of_the_process_it_names(tmp_path: Path) -> None:
    clock = _Clock()
    ask = local_state.ask_to_stop_if_idle(tmp_path, 4321, RUN, QUIET, clock=clock)

    assert (ask.quiet, ask.by) == (QUIET, clock.now + local_state.ANSWER_SECONDS)
    assert ask.id and ask.id != local_state.ask_to_stop_if_idle(tmp_path, 4321, RUN, QUIET).id
    ask = local_state.ask_to_stop_if_idle(tmp_path, 4321, RUN, QUIET, clock=clock)
    # Asked of another process: not this one's to take.
    assert local_state.stop_if_idle_asked(tmp_path, 4322, RUN) is None
    assert (tmp_path / "stop-if-idle").exists()
    assert local_state.stop_if_idle_asked(tmp_path, 4321, RUN) == ask
    assert local_state.stop_if_idle_asked(tmp_path, 4321, RUN) is None
    assert not (tmp_path / "stop-if-idle").exists()
    if sys.platform != "win32":
        local_state.ask_to_stop_if_idle(tmp_path, 4321, RUN, QUIET)
        assert (tmp_path / "stop-if-idle").stat().st_mode & 0o077 == 0


def test_a_stop_if_idle_is_not_taken_by_a_later_process_with_the_same_number(
    tmp_path: Path,
) -> None:
    """Windows gives a process's number out again. An ask that named the
    number alone, left in the folder by a program that went away, was the
    next daemon's to take if it happened to get that number: it stopped
    with nobody waiting to take its place. An ask names the run as well,
    by a name the daemon made up when it started."""
    earlier, later = DaemonState(tmp_path), DaemonState(tmp_path)
    assert earlier._pid == later._pid and earlier.run != later.run
    ask = local_state.ask_to_stop_if_idle(tmp_path, earlier._pid, earlier.run, QUIET)

    assert later._look(None).if_idle is None
    assert (tmp_path / "stop-if-idle").exists(), "left for the one it names"
    assert earlier._look(None).if_idle == ask
    assert not (tmp_path / "stop-if-idle").exists()


@pytest.mark.parametrize(
    "held",
    [
        b"",
        b"4321",
        b"[4321, 300, 1]",
        b'{"pid": 4321}',
        # As it was before an ask named a run and had a name of its own.
        b'{"pid": 4321, "quiet": 300, "by": 1}',
        b'{"pid": 4321, "run": "0123456789abcdef", "quiet": 300, "by": 1}',
        b'{"pid": 4321, "quiet": 300, "by": 1, "id": "an-ask"}',
        b'{"pid": 4321, "run": "0123456789abcdef", "quiet": 300, "by": 1, "id": ""}',
        b'{"pid": 4321, "run": "0123456789abcdef", "quiet": 300, "by": 1, "id": 7}',
        b'{"pid": 4321, "run": "0123456789abcdef", "quiet": "long", "by": 1, "id": "an-ask"}',
        b'{"pid": 4321, "run": "0123456789abcdef", "quiet": -1, "by": 1, "id": "an-ask"}',
        b'{"pid": 4321, "run": "0123456789abcdef", "quiet": NaN, "by": 1, "id": "an-ask"}',
        b'{"pid": "it", "run": "0123456789abcdef", "quiet": 300, "by": 1, "id": "an-ask"}',
        b'{"pid": 4321, "run": "another-run", "quiet": 300, "by": 1, "id": "an-ask"}',
    ],
)
def test_a_file_that_is_no_such_ask_asks_nothing(tmp_path: Path, held: bytes) -> None:
    (tmp_path / "stop-if-idle").write_bytes(held)
    ask = local_state.IdleStop(quiet=QUIET, by=1.0, id="its-own")

    assert not local_state.withdraw_stop_if_idle(tmp_path, ask), "not this asker's to take back"
    assert (tmp_path / "stop-if-idle").read_bytes() == held
    assert local_state.stop_if_idle_asked(tmp_path, 4321, RUN) is None


def test_a_no_is_the_answer_to_the_ask_it_was_given_for(tmp_path: Path) -> None:
    clock = _Clock()
    state = DaemonState(tmp_path, clock=clock)
    first = local_state.ask_to_stop_if_idle(tmp_path, os.getpid(), state.run, QUIET, clock=clock)
    assert not local_state.declined(tmp_path, first)

    state.decline(first)
    give_up = time.monotonic() + 30
    while not local_state.declined(tmp_path, first):
        assert time.monotonic() < give_up, "the no was never written"
        time.sleep(0.01)

    # The next ask is not answered by the no to the one before it: not when
    # that no is still there, and it is taken away as the next is asked.
    later = local_state.IdleStop(quiet=QUIET, by=first.by, id="asked-in-the-same-instant")
    assert not local_state.declined(tmp_path, later)
    clock.now += 60
    second = local_state.ask_to_stop_if_idle(tmp_path, os.getpid(), state.run, QUIET, clock=clock)
    assert not local_state.declined(tmp_path, second)
    assert not (tmp_path / "not-idle").exists()
    # And an ask stands only for as long as its asker waits.
    assert state.stands(second)
    clock.now += local_state.ANSWER_SECONDS + 0.5
    assert not state.stands(second)


def test_an_asker_takes_back_its_own_ask_and_no_other(tmp_path: Path) -> None:
    """When it stops waiting, whatever it was told: an ask left in the
    folder outlives the wait for it. But not the ask that is there in its
    place, which is a later one's to take back."""
    state = DaemonState(tmp_path)
    first = local_state.ask_to_stop_if_idle(tmp_path, os.getpid(), state.run, QUIET)
    second = local_state.ask_to_stop_if_idle(tmp_path, os.getpid(), state.run, QUIET)

    assert not local_state.withdraw_stop_if_idle(tmp_path, first)
    assert (tmp_path / "stop-if-idle").exists()
    assert local_state.withdraw_stop_if_idle(tmp_path, second)
    assert not (tmp_path / "stop-if-idle").exists()
    assert local_state.stop_if_idle_asked(tmp_path, os.getpid(), state.run) is None
    # One the daemon took is no longer there to take back.
    assert not local_state.withdraw_stop_if_idle(tmp_path, second)


def test_an_ask_a_reader_has_open_for_an_instant_is_still_taken_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows refuses to delete a file another process has open, which
    the daemon has for the instant its look takes. Given up at the first
    refusal, the ask stayed in the folder after the wait for it."""
    ask = local_state.ask_to_stop_if_idle(tmp_path, os.getpid(), RUN, QUIET)
    unlink, refused = Path.unlink, []

    def open_elsewhere(path: Path, *given: Any, **more: Any) -> None:
        if path.name == "stop-if-idle" and len(refused) < 2:
            refused.append(path)
            raise PermissionError(13, "The process cannot access the file", str(path))
        unlink(path, *given, **more)

    monkeypatch.setattr(Path, "unlink", open_elsewhere)

    assert local_state.withdraw_stop_if_idle(tmp_path, ask)
    assert len(refused) == 2 and not (tmp_path / "stop-if-idle").exists()


def test_a_yes_is_the_daemons_last_word_and_names_the_ask(tmp_path: Path) -> None:
    """Only that: a daemon that stopped for anything else has not said
    that nothing is using the computer, however cleanly it ended."""
    state = DaemonState(tmp_path)
    ask = local_state.ask_to_stop_if_idle(tmp_path, os.getpid(), state.run, QUIET)
    assert local_state.stopped_for(tmp_path, os.getpid()) is None, "it has no last word yet"

    state.accept(ask)
    state._put(state._payload())
    assert local_state.stopped_for(tmp_path, os.getpid()) is None, "nor before it has stopped"

    state.close("stopped")

    last = local_state.read(tmp_path)
    assert last is not None and (last.phase, last.why, last.live) == (STOPPED, "idle", False)
    assert last.answered == ask.id and last.run == state.run
    assert local_state.stopped_for(tmp_path, os.getpid()) == ask.id
    assert local_state.stopped_for(tmp_path, os.getpid() + 1) is None, "another process's word"
    assert (
        local_state.describe(last) == "Stopped when asked to, while this computer was not in use."
    )


@pytest.mark.parametrize("why", ["stopped", "revoked", "replaced", "signed_out", "crashed"])
def test_a_daemon_that_ended_for_another_reason_has_not_said_yes(tmp_path: Path, why: str) -> None:
    state = DaemonState(tmp_path)
    local_state.ask_to_stop_if_idle(tmp_path, os.getpid(), state.run, QUIET)

    state.close(why)

    last = local_state.read(tmp_path)
    assert last is not None and (last.phase, last.why, last.answered) == (STOPPED, why, None)
    assert local_state.stopped_for(tmp_path, os.getpid()) is None


@pytest.mark.parametrize("why", ["waiting", "setting", "crashed", "refused"])
def test_a_daemon_that_said_yes_and_then_failed_on_its_way_out_says_the_failure(
    tmp_path: Path, why: str
) -> None:
    state = DaemonState(tmp_path)
    state.accept(local_state.ask_to_stop_if_idle(tmp_path, os.getpid(), state.run, QUIET))

    state.close(why)

    last = local_state.read(tmp_path)
    assert last is not None and (last.why, last.answered) == (why, None)
    assert local_state.stopped_for(tmp_path, os.getpid()) is None


def test_a_daemon_that_starts_takes_away_every_ask_it_finds(tmp_path: Path) -> None:
    """None can be for it: an ask names a run, and this one's name is new.
    One for an earlier process is taken away whatever number it names,
    this process's own among them: a program that went away while it
    waited left it for a process that may have had this number."""
    config = _config(tmp_path)
    where = local_state.folder(config)
    for pid in (os.getpid() + 1, os.getpid()):
        local_state.ask_to_stop_if_idle(where, pid, RUN, QUIET)
        local_state.write_file(where / "not-idle", b"an-earlier-ask")

        state = DaemonState.open(config)
        try:
            assert not (where / "stop-if-idle").exists() and not (where / "not-idle").exists()
        finally:
            state.close("stopped")

    (where / "stop-if-idle").write_bytes(b"not an ask")
    DaemonState.open(config).close("stopped")
    assert not (where / "stop-if-idle").exists()


@pytest.mark.asyncio
async def test_an_ask_left_for_an_earlier_process_with_the_same_number_stops_no_daemon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A daemon was asked, and ended before it came to the ask; its asker
    went away without taking the ask back. The next daemon has the same
    process number, and nothing is using this computer. It is not stopped:
    nobody waits to put anything in its place."""
    config = _config(tmp_path)
    where = local_state.folder(config)
    earlier = DaemonState.open(config)
    left = local_state.ask_to_stop_if_idle(where, os.getpid(), earlier.run, QUIET)
    earlier.close("crashed")
    assert (where / "stop-if-idle").exists()

    machine = _Machine(tmp_path, monkeypatch)
    assert not (where / "stop-if-idle").exists(), "taken away as the daemon started"
    # And had it been written a moment later, with the daemon running.
    local_state.write_file(
        where / "stop-if-idle",
        json.dumps(
            {
                "pid": os.getpid(),
                "run": earlier.run,
                "quiet": left.quiet,
                "by": left.by,
                "id": left.id,
            }
        ).encode("ascii"),
    )
    daemon = machine.daemon
    run = daemon._run_task = asyncio.ensure_future(asyncio.sleep(3600))
    try:
        for _tick in range(3):
            await daemon._do_as_asked(machine.state, await machine.state.tick())

        assert not run.cancelling() and not daemon._stopping_idle and not daemon._ending
        assert (where / "stop-if-idle").exists() and not (where / "not-idle").exists()
    finally:
        run.cancel()
        await asyncio.gather(run, return_exceptions=True)
        machine.state.close("stopped")
    assert local_state.stopped_for(where, os.getpid()) is None


@pytest.mark.asyncio
async def test_a_daemon_that_nothing_is_using_stops_when_asked_to_if_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As it does for a stop: `start` handles the cancel as SIGTERM's."""
    platform = _Platform(monkeypatch)
    machine = _Machine(tmp_path, monkeypatch)
    machine.start()
    try:
        await platform.connected(1)
        await machine.says(CONNECTED)

        # Asked of another process, or of another run of this one: not
        # this daemon's to take.
        for pid, run in ((os.getpid() + 1, machine.state.run), (os.getpid(), RUN)):
            local_state.ask_to_stop_if_idle(machine.where, pid, run, QUIET)
            for _tick in range(20):
                await asyncio.sleep(0.01)
            assert machine.task is not None and not machine.task.done()
            assert (machine.where / "stop-if-idle").exists()

        ask = local_state.ask_to_stop_if_idle(machine.where, os.getpid(), machine.state.run, QUIET)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(machine.task, timeout=30)
        assert not (machine.where / "stop-if-idle").exists()
        assert not local_state.declined(machine.where, ask)
        # Not said before it has stopped: its asker goes by a daemon that ended.
        assert local_state.stopped_for(machine.where, os.getpid()) is None
    finally:
        await machine.stop()

    # Its yes, in so many words: why it stopped, and for which ask.
    last = local_state.read(machine.where)
    assert last is not None and (last.phase, last.why, last.answered) == (STOPPED, "idle", ask.id)
    assert local_state.stopped_for(machine.where, os.getpid()) == ask.id


@pytest.mark.asyncio
async def test_a_daemon_with_a_request_under_way_says_no_and_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The request is not cut off: it is served to its end, on a
    connection that stays open."""
    platform = _Platform(monkeypatch)
    machine = _Machine(tmp_path, monkeypatch)
    served: list[str] = []
    under_way, let_end = asyncio.Event(), asyncio.Event()

    async def handle(msg: Any, **_more: Any) -> Any:
        under_way.set()
        await let_end.wait()
        served.append(msg.id)
        return make_ack(msg.id)

    monkeypatch.setattr(machine.daemon, "_handle", handle)
    machine.start()
    try:
        socket = await platform.connected(1)
        await machine.says(CONNECTED)
        await machine.daemon._on_frame(socket, _a_request("a-folder-listing"))
        await asyncio.wait_for(under_way.wait(), timeout=30)

        ask = local_state.ask_to_stop_if_idle(machine.where, os.getpid(), machine.state.run, QUIET)
        await _until(lambda: local_state.declined(machine.where, ask), "the daemon said no")

        assert not (machine.where / "stop-if-idle").exists()
        assert machine.task is not None and not machine.task.done()
        assert not machine.daemon._stopping_idle and not socket.closed.is_set()
        let_end.set()
        await _until(lambda: served == ["a-folder-listing"], "the request was served")
    finally:
        let_end.set()
        await machine.stop()

    # Stopped afterwards, for something else: that is no yes to the ask.
    last = local_state.read(machine.where)
    assert last is not None and (last.phase, last.why, last.answered) == (STOPPED, "stopped", None)
    assert local_state.stopped_for(machine.where, os.getpid()) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("whose", ["the machine's own", "a chat's"])
async def test_a_request_that_ended_a_moment_ago_holds_the_stop_for_the_quiet_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, whose: str
) -> None:
    """A chat's work is many requests with the model's thinking between
    them. The time is the daemon's own count, from the end of the last
    request, whichever connection it came on."""
    machine = _Machine(tmp_path, monkeypatch)
    daemon = machine.daemon

    async def parked_run(_child: ShimDaemon) -> None:
        await asyncio.Future()

    async def handle(msg: Any, **_more: Any) -> Any:
        return make_ack(msg.id)

    monkeypatch.setattr(ShimDaemon, "run", parked_run)
    run = daemon._run_task = asyncio.ensure_future(asyncio.sleep(3600))
    try:
        assert daemon._quiet_for(QUIET), "no request yet"
        await daemon._start_child_session(_a_chat(tmp_path))
        serves = daemon._child_sessions["session-1"].daemon if whose == "a chat's" else daemon
        serves._semaphore = asyncio.Semaphore(1)
        monkeypatch.setattr(serves, "_handle", handle)
        await serves._dispatch(
            _Takes(), FileStatMessage(id="stat", ts=now_ts(), payload=FileStatPayload(path="a"))
        )

        ended = daemon._last_request_ended
        assert ended is not None and 0 <= time.monotonic() - ended < 60

        # As if it had ended a minute short of the quiet time ago.
        daemon._last_request_ended = ended - (QUIET - 60)
        first = local_state.ask_to_stop_if_idle(
            machine.where, os.getpid(), machine.state.run, QUIET
        )
        await daemon._do_as_asked(machine.state, await machine.state.tick())
        await _until(lambda: local_state.declined(machine.where, first), "the daemon said no")
        assert not run.cancelling() and not daemon._stopping_idle

        # And the whole of it ago.
        daemon._last_request_ended = ended - QUIET
        local_state.ask_to_stop_if_idle(machine.where, os.getpid(), machine.state.run, QUIET)
        await daemon._do_as_asked(machine.state, await machine.state.tick())
        assert run.cancelling() and daemon._stopping_idle and daemon._ending
    finally:
        run.cancel()
        await asyncio.gather(run, return_exceptions=True)
        await daemon._shutdown_children()
        machine.state.close("stopped")


@pytest.mark.asyncio
async def test_a_request_that_arrives_as_the_daemon_decides_to_stop_is_refused_not_cut_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stop takes a while to reach the chats: the machine's session
    closes first. A request that came in between was started, and then
    cut off when the stop got to it. From the step that decides, the
    machine's connection and every chat's refuse what arrives, unserved."""
    machine = _Machine(tmp_path, monkeypatch)
    daemon = machine.daemon
    served: list[str] = []

    async def parked_run(_child: ShimDaemon) -> None:
        await asyncio.Future()

    async def handle(msg: Any, **_more: Any) -> Any:
        served.append(msg.id)
        return make_ack(msg.id)

    monkeypatch.setattr(ShimDaemon, "run", parked_run)
    run = daemon._run_task = asyncio.ensure_future(asyncio.sleep(3600))
    try:
        await daemon._start_child_session(_a_chat(tmp_path))
        open_chat = daemon._child_sessions["session-1"]
        chat = open_chat.daemon
        for session in (daemon, chat):
            session._semaphore = asyncio.Semaphore(4)
            monkeypatch.setattr(session, "_handle", handle)
        ask = local_state.IdleStop(quiet=QUIET, by=time.time() + 60, id="an-ask")

        await daemon._do_as_asked(machine.state, Asked(paused=False, stop=False, if_idle=ask))

        # In that same step, before anything of the stop has run: the chat
        # is still open, and neither connection takes a request.
        assert run.cancelling() and not open_chat.task.cancelling()
        its_connection, the_machines = _Takes(), _Takes()
        await chat._on_frame(its_connection, _a_request("as-it-decided"))
        await daemon._on_frame(the_machines, _a_request("on-the-machines"))
        await chat._cancel_dispatch_tasks()
        await daemon._cancel_dispatch_tasks()

        assert served == []
        for connection, request in (
            (its_connection, "as-it-decided"),
            (the_machines, "on-the-machines"),
        ):
            [refused] = connection.sent
            assert isinstance(refused, ErrorMessage) and refused.id == request
            assert refused.payload.code == ErrorCode.SHIM_OVERLOADED
            assert refused.payload.details == {"reason": "stopping"}
        assert not local_state.declined(machine.where, ask)
    finally:
        run.cancel()
        await asyncio.gather(run, return_exceptions=True)
        await daemon._shutdown_children()
        machine.state.close("stopped")


@pytest.mark.asyncio
async def test_a_request_that_arrived_just_before_the_decision_holds_the_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Taken in, and its work not begun yet: it counts as under way."""
    machine = _Machine(tmp_path, monkeypatch)
    daemon = machine.daemon
    served: list[str] = []

    async def handle(msg: Any, **_more: Any) -> Any:
        served.append(msg.id)
        return make_ack(msg.id)

    monkeypatch.setattr(daemon, "_handle", handle)
    daemon._semaphore = asyncio.Semaphore(4)
    run = daemon._run_task = asyncio.ensure_future(asyncio.sleep(3600))
    connection = _Takes()
    try:
        await daemon._on_frame(connection, _a_request("just-before"))
        assert served == [], "its task has not run yet"
        ask = local_state.IdleStop(quiet=0.0, by=time.time() + 60, id="an-ask")

        await daemon._do_as_asked(machine.state, Asked(paused=False, stop=False, if_idle=ask))

        assert not run.cancelling() and not daemon._stopping_idle
        await _until(lambda: served == ["just-before"], "the request was served")
        await _until(lambda: local_state.declined(machine.where, ask), "the daemon said no")
    finally:
        run.cancel()
        await asyncio.gather(run, return_exceptions=True)
        await daemon._cancel_dispatch_tasks()
        machine.state.close("stopped")


@pytest.mark.asyncio
async def test_an_ask_the_daemon_comes_to_too_late_neither_stops_it_nor_is_answered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its asker has stopped waiting, and would start nothing in the
    daemon's place: the computer would stay unconnected."""
    machine = _Machine(tmp_path, monkeypatch)
    daemon = machine.daemon
    run = daemon._run_task = asyncio.ensure_future(asyncio.sleep(3600))
    try:
        late = local_state.IdleStop(quiet=QUIET, by=time.time() - 1, id="an-ask")

        await daemon._do_as_asked(machine.state, Asked(paused=False, stop=False, if_idle=late))
        await asyncio.sleep(0.05)

        assert not run.cancelling() and not daemon._stopping_idle and not daemon._ending
        assert not (machine.where / "not-idle").exists()
    finally:
        run.cancel()
        await asyncio.gather(run, return_exceptions=True)
        machine.state.close("stopped")
    # Stopped for something else afterwards: no yes to an ask it never took up.
    assert local_state.stopped_for(machine.where, os.getpid()) is None


@pytest.mark.asyncio
async def test_chats_that_a_pause_is_still_closing_hold_the_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    machine = _Machine(tmp_path, monkeypatch)
    daemon = machine.daemon
    assert daemon._quiet_for(QUIET)

    daemon._paused_chats_ending = asyncio.get_running_loop().create_future()
    assert not daemon._quiet_for(QUIET)

    daemon._paused_chats_ending.set_result(None)
    assert daemon._quiet_for(QUIET)
    machine.state.close("stopped")


@pytest.mark.asyncio
@pytest.mark.parametrize("whose", ["the machine's own", "a chat's"])
async def test_a_request_its_session_let_go_of_holds_the_stop_until_it_has_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, whose: str
) -> None:
    """A change held up in a thread can't be stopped. A session that
    closes waits a while for it and then lets go of it, and a chat that has
    ended is no longer among the chats: it is still changing this computer,
    and the quiet time counts from its end."""
    machine = _Machine(tmp_path, monkeypatch)
    daemon = machine.daemon
    held_up, under_way = threading.Event(), asyncio.Event()
    served: list[str] = []

    async def parked_run(_child: ShimDaemon) -> None:
        await asyncio.Future()

    async def handle(msg: Any, **_more: Any) -> Any:
        under_way.set()
        await handlers._read_in_a_thread(held_up.wait, 30)
        served.append(msg.id)
        return make_ack(msg.id)

    monkeypatch.setattr(ShimDaemon, "run", parked_run)
    monkeypatch.setattr(daemon_module, "DISPATCH_DRAIN_SECONDS", 0.05)
    run = daemon._run_task = asyncio.ensure_future(asyncio.sleep(3600))
    try:
        await daemon._start_child_session(_a_chat(tmp_path))
        serves = daemon._child_sessions["session-1"].daemon if whose == "a chat's" else daemon
        serves._semaphore = asyncio.Semaphore(1)
        monkeypatch.setattr(serves, "_handle", handle)
        await serves._on_frame(_Takes(), _a_request("held-up"))
        await asyncio.wait_for(under_way.wait(), timeout=30)

        # Its session closes, waits for it, and lets go of it. A chat that
        # has ended is no longer among the machine's.
        await serves._cancel_dispatch_tasks()
        await daemon._stop_child_session("session-1")
        assert not daemon._has_work() and not serves._has_work()
        assert not daemon._child_sessions and served == []

        ask = local_state.ask_to_stop_if_idle(machine.where, os.getpid(), machine.state.run, 0.0)
        await daemon._do_as_asked(machine.state, await machine.state.tick())
        await _until(lambda: local_state.declined(machine.where, ask), "the daemon said no")
        assert not run.cancelling() and not daemon._stopping_idle

        held_up.set()
        await _until(lambda: not daemon._requests_not_ended, "the request ended")
        # From its end: the quiet time is counted from there, as for any other.
        ended = daemon._last_request_ended
        assert ended is not None and 0 <= time.monotonic() - ended < 60
        assert not daemon._quiet_for(QUIET) and daemon._quiet_for(0.0)
    finally:
        held_up.set()
        run.cancel()
        await asyncio.gather(run, return_exceptions=True)
        await daemon._shutdown_children()
        machine.state.close("stopped")


@pytest.mark.asyncio
async def test_a_refreshed_sign_in_that_is_not_stored_yet_holds_the_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The keychain could not take the pair a refresh returned, so it is
    in this process alone, and the keychain's refresh token is used up: a
    daemon that stopped now would have to be signed in again. It says no,
    stores the pair on a later try, and can say yes to the next ask."""
    machine = _Machine(tmp_path, monkeypatch)
    daemon = machine.daemon
    run = daemon._run_task = asyncio.ensure_future(asyncio.sleep(3600))
    try:
        monkeypatch.setattr(daemon.token_store, "unsaved_refresh", object(), raising=False)
        ask = local_state.ask_to_stop_if_idle(machine.where, os.getpid(), machine.state.run, 0.0)
        await daemon._do_as_asked(machine.state, await machine.state.tick())
        await _until(lambda: local_state.declined(machine.where, ask), "the daemon said no")
        assert not run.cancelling() and not daemon._stopping_idle

        # Stored.
        monkeypatch.setattr(daemon.token_store, "unsaved_refresh", None, raising=False)
        local_state.ask_to_stop_if_idle(machine.where, os.getpid(), machine.state.run, 0.0)
        await daemon._do_as_asked(machine.state, await machine.state.tick())
        assert run.cancelling() and daemon._stopping_idle
    finally:
        run.cancel()
        await asyncio.gather(run, return_exceptions=True)
        machine.state.close("stopped")


@pytest.mark.asyncio
@pytest.mark.parametrize("whose", ["the machine's own", "a chat's"])
async def test_a_refresh_of_the_sign_in_that_is_under_way_holds_the_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, whose: str
) -> None:
    """The refresh token has been sent and the answer hasn't come: the
    platform may have replaced it already, and nothing holds the new pair
    yet, this process included. A daemon that stopped now would end the
    task that waits for the answer, and would have to be signed in again.
    It says no, and yes to an ask that comes once the refresh has ended."""
    machine = _Machine(tmp_path, monkeypatch)
    daemon = machine.daemon
    sent, answered = asyncio.Event(), asyncio.Event()

    class _Exchanging:
        def __init__(self, *_whose: object, **_asked: object) -> None:
            pass

        async def refresh_token(self) -> None:
            sent.set()
            await answered.wait()

    async def parked_run(_child: ShimDaemon) -> None:
        await asyncio.Future()

    monkeypatch.setattr(auth, "OAuthFlow", _Exchanging)
    monkeypatch.setattr(ShimDaemon, "run", parked_run)
    run = daemon._run_task = asyncio.ensure_future(asyncio.sleep(3600))
    refreshing: asyncio.Future[str | None] | None = None
    try:
        await daemon._start_child_session(_a_chat(tmp_path))
        refreshes = daemon._child_sessions["session-1"].daemon if whose == "a chat's" else daemon
        refreshing = asyncio.ensure_future(
            refreshes._get_access_token(refresh_on_fail=True, rejected_token=SIGNED_IN_WITH)
        )
        await asyncio.wait_for(sent.wait(), timeout=30)
        # Nothing else of the daemon's says so: no request, and no pair yet.
        assert not daemon._has_work() and not daemon._holding_unsaved_tokens()

        ask = local_state.ask_to_stop_if_idle(machine.where, os.getpid(), machine.state.run, 0.0)
        await daemon._do_as_asked(machine.state, await machine.state.tick())
        await _until(lambda: local_state.declined(machine.where, ask), "the daemon said no")
        assert not run.cancelling() and not daemon._stopping_idle

        answered.set()
        assert await asyncio.wait_for(refreshing, timeout=30) == SIGNED_IN_WITH
        local_state.ask_to_stop_if_idle(machine.where, os.getpid(), machine.state.run, 0.0)
        await daemon._do_as_asked(machine.state, await machine.state.tick())
        assert run.cancelling() and daemon._stopping_idle
    finally:
        answered.set()
        run.cancel()
        await asyncio.gather(run, *([refreshing] if refreshing else []), return_exceptions=True)
        await daemon._shutdown_children()
        machine.state.close("stopped")


# What the keychain holds once a refresh of the sign-in has been answered.
REFRESHED = "what a refresh stored"
# What the daemon's log says while its end waits for such an answer, and
# when it stops waiting.
WAITS_FOR_THE_ANSWER = "once the sign-in's refresh has been answered"
STOPS_WITHOUT_IT = "stopping without it"


class _Keychain:
    """The keychain's stand-in: the sign-in it holds, which a refresh
    replaces."""

    def __init__(self) -> None:
        self.holds = SIGNED_IN_WITH

    async def get_access_token(self) -> str:
        return self.holds


class _Exchange:
    """The platform's end of a refresh of the sign-in: each one sent is
    counted, and is answered when the test says, with a sign-in that the
    daemon's store then holds."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.sent, self.answered = asyncio.Event(), asyncio.Event()
        self.times = 0
        exchange = self

        class Flow:
            def __init__(self, _config: object, store: Any, **_asked: object) -> None:
                self.store = store

            async def refresh_token(self) -> None:
                exchange.times += 1
                exchange.sent.set()
                await exchange.answered.wait()
                self.store.holds = REFRESHED

        monkeypatch.setattr(auth, "OAuthFlow", Flow)


def _decides_to_stop(stop: str) -> Asked:
    """What the daemon finds asked of it, for a stop it says yes to."""
    if stop == "asked for":
        return Asked(paused=False, stop=True)
    ask = local_state.IdleStop(quiet=0.0, by=time.time() + 60, id="an-ask")
    return Asked(paused=False, stop=False, if_idle=ask)


STOPS = ["asked for if nothing is using this computer", "asked for"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", STOPS)
@pytest.mark.parametrize("whose", ["the machine's own", "a chat's"])
async def test_a_refresh_asked_for_in_the_step_that_decides_to_stop_sends_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, whose: str, stop: str
) -> None:
    """A connection was refused (401) in the turn of the loop before the
    daemon looked at what is under way. The refresh is asked for and its
    task has not run, so it holds no lock, and the daemon says yes to a
    stop asked for if nothing is using this computer. Begun now, its
    request would be on its way when the process ends, and the platform
    replaces the refresh token as it answers: it sends nothing. Its caller
    is told to try again, and not that the sign-in was refused, which
    would sign this computer out."""
    machine = _Machine(tmp_path, monkeypatch)
    daemon = machine.daemon
    exchange = _Exchange(monkeypatch)

    async def parked_run(_child: ShimDaemon) -> None:
        await asyncio.Future()

    monkeypatch.setattr(ShimDaemon, "run", parked_run)
    run = daemon._run_task = asyncio.ensure_future(asyncio.sleep(3600))
    refreshing: asyncio.Future[str | None] | None = None
    try:
        await daemon._start_child_session(_a_chat(tmp_path))
        refreshes = daemon._child_sessions["session-1"].daemon if whose == "a chat's" else daemon
        refreshing = asyncio.ensure_future(
            refreshes._get_access_token(refresh_on_fail=True, rejected_token=SIGNED_IN_WITH)
        )
        # One turn: the refresh is asked for, and its own task has not run.
        await asyncio.sleep(0)
        assert daemon._refreshes and not daemon._token_refresh_lock.locked()
        assert exchange.times == 0

        await daemon._do_as_asked(machine.state, _decides_to_stop(stop))

        # Nothing held the stop.
        assert run.cancelling() and daemon._ending
        assert daemon._stopping_idle == (stop != "asked for")
        await _until(lambda: refreshing.done() or exchange.times > 0, "the refresh ended")
        assert exchange.times == 0, "sent under a daemon that is stopping"
        with pytest.raises(TokenRefreshUnavailableError):
            await refreshing
    finally:
        exchange.answered.set()
        run.cancel()
        await asyncio.gather(run, *([refreshing] if refreshing else []), return_exceptions=True)
        await daemon._shutdown_children()
        machine.state.close("stopped")


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", STOPS)
async def test_a_refresh_a_chat_asks_for_once_the_daemon_has_decided_to_stop_sends_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    """The stop takes a while to reach the chats: the machine's session
    closes first. A chat's connection that is refused (401) in between asks
    for a refresh under a daemon that is on its way out, which the stop
    would cut off with its request sent."""
    machine = _Machine(tmp_path, monkeypatch)
    daemon = machine.daemon
    exchange = _Exchange(monkeypatch)

    async def parked_run(_child: ShimDaemon) -> None:
        await asyncio.Future()

    monkeypatch.setattr(ShimDaemon, "run", parked_run)
    run = daemon._run_task = asyncio.ensure_future(asyncio.sleep(3600))
    refreshing: asyncio.Future[str | None] | None = None
    try:
        await daemon._start_child_session(_a_chat(tmp_path))
        open_chat = daemon._child_sessions["session-1"]

        await daemon._do_as_asked(machine.state, _decides_to_stop(stop))

        # Before anything of the stop has run: the chat is still open.
        assert run.cancelling() and not open_chat.task.cancelling()
        refreshing = asyncio.ensure_future(
            open_chat.daemon._get_access_token(refresh_on_fail=True, rejected_token=SIGNED_IN_WITH)
        )
        await _until(lambda: refreshing.done() or exchange.times > 0, "the refresh ended")
        assert exchange.times == 0, "sent under a daemon that is stopping"
        with pytest.raises(TokenRefreshUnavailableError):
            await refreshing
    finally:
        exchange.answered.set()
        run.cancel()
        await asyncio.gather(run, *([refreshing] if refreshing else []), return_exceptions=True)
        await daemon._shutdown_children()
        machine.state.close("stopped")


class _SlowToRead:
    """A stored sign-in whose refresh token takes a while to read: a
    keychain that asks first, or another process that has the record's
    turn. The real refresh runs on it (auth.OAuthFlow), with the platform's
    end counted."""

    unsaved_refresh: auth.RefreshedTokens | None = None

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.holds = SIGNED_IN_WITH
        self.reading, self.read = asyncio.Event(), asyncio.Event()
        self.sent = 0
        store = self

        async def exchange(_flow: auth.OAuthFlow, refresh: str) -> auth.RefreshedTokens:
            store.sent += 1
            return auth.RefreshedTokens(refresh, REFRESHED, "the-next-refresh-token")

        monkeypatch.setattr(auth.OAuthFlow, "_exchange_refresh_token", exchange)

    @contextlib.asynccontextmanager
    async def turn(self) -> AsyncIterator[None]:
        yield

    async def get_access_token(self) -> str:
        return self.holds

    async def get_refresh_token(self) -> str:
        self.reading.set()
        await self.read.wait()
        return "the-stored-refresh-token"

    async def store_refreshed(self, tokens: auth.RefreshedTokens) -> bool:
        self.holds = tokens.access_token
        return True


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["asked for", "the run's own end"])
async def test_a_refresh_still_reading_the_stored_sign_in_when_the_stop_is_decided_sends_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    """A refresh has the lock and has sent nothing: it is waiting for the
    stored sign-in (its turn, which another process may hold, or the
    keychain's read). A stop decided now must find the request unsent
    however long that wait goes on: sent late in the stop, it would have
    only what is left of the stop's wait to be answered in.

    A stop asked for if nothing is using this computer is refused while a
    refresh holds the lock (_quiet_for), so it is not one of the cases."""
    machine = _Machine(tmp_path, monkeypatch)
    daemon = machine.daemon
    store = _SlowToRead(monkeypatch)
    daemon.token_store = store  # type: ignore[assignment]
    run = daemon._run_task = asyncio.ensure_future(asyncio.sleep(3600))
    refreshing: asyncio.Future[str | None] | None = None
    try:
        refreshing = asyncio.ensure_future(
            daemon._get_access_token(refresh_on_fail=True, rejected_token=SIGNED_IN_WITH)
        )
        await asyncio.wait_for(store.reading.wait(), timeout=30)
        assert daemon._token_refresh_lock.locked() and store.sent == 0

        if stop == "asked for":
            await daemon._do_as_asked(machine.state, _decides_to_stop(stop))
        else:
            # What the run's clean-up does first, whatever ended it.
            daemon._ending = True
        store.read.set()

        with pytest.raises(TokenRefreshUnavailableError, match="is stopping"):
            await asyncio.wait_for(refreshing, timeout=30)
        assert store.sent == 0, "sent under a daemon that is stopping"
        assert store.holds == SIGNED_IN_WITH and store.unsaved_refresh is None
    finally:
        store.read.set()
        run.cancel()
        await asyncio.gather(run, *([refreshing] if refreshing else []), return_exceptions=True)
        machine.state.close("stopped")


@pytest.mark.asyncio
async def test_a_refresh_under_a_daemon_that_is_not_stopping_is_sent_after_the_same_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    machine = _Machine(tmp_path, monkeypatch)
    daemon = machine.daemon
    store = _SlowToRead(monkeypatch)
    daemon.token_store = store  # type: ignore[assignment]
    try:
        refreshing = asyncio.ensure_future(
            daemon._get_access_token(refresh_on_fail=True, rejected_token=SIGNED_IN_WITH)
        )
        await asyncio.wait_for(store.reading.wait(), timeout=30)
        store.read.set()

        assert await asyncio.wait_for(refreshing, timeout=30) == REFRESHED
        assert store.sent == 1
    finally:
        machine.state.close("stopped")


@pytest.mark.asyncio
async def test_a_pair_that_waits_to_be_stored_is_stored_though_nothing_may_be_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exchange went through earlier and its pair could not be stored.
    Storing it sends nothing, and a daemon that is ending has every reason
    to: the keychain holds a refresh token that is used up."""
    store = _SlowToRead(monkeypatch)
    store.read.set()
    store.unsaved_refresh = auth.RefreshedTokens(
        "the-stored-refresh-token", REFRESHED, "the-next-refresh-token"
    )
    flow = auth.OAuthFlow(_config(tmp_path), store, may_send=lambda: False)  # type: ignore[arg-type]

    await flow.refresh_token()

    assert store.sent == 0
    assert store.holds == REFRESHED and store.unsaved_refresh is None


@pytest.mark.asyncio
@pytest.mark.parametrize("refused", [SIGNED_IN_WITH, "an-older-access-token"])
@pytest.mark.parametrize("pair", ["this sign-in's", "an earlier sign-in's"])
async def test_a_daemon_that_is_ending_still_stores_a_pair_that_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pair: str, refused: str
) -> None:
    """The keychain could not take the new pair when its exchange was
    answered, and holds a refresh token that is used up. A refresh asked
    for while the daemon is ending is the pair's last chance to be kept,
    and stores it. One that belongs to a sign-in the keychain no longer
    holds is dropped as ever, and nothing is sent for the stored one."""
    machine = _Machine(tmp_path, monkeypatch)
    daemon = machine.daemon
    store = _SlowToRead(monkeypatch)
    store.read.set()
    used = "the-stored-refresh-token" if pair == "this sign-in's" else "another-refresh-token"
    store.unsaved_refresh = auth.RefreshedTokens(used, REFRESHED, "the-next-refresh-token")
    daemon.token_store = store  # type: ignore[assignment]
    try:
        daemon._end_from_here()

        # Whichever token the connection was refused with: one that is not
        # the stored one must not take the way out that leaves the pair
        # waiting.
        refreshing = daemon._get_access_token(refresh_on_fail=True, rejected_token=refused)
        if pair == "this sign-in's":
            assert await asyncio.wait_for(refreshing, timeout=30) == REFRESHED
            assert store.holds == REFRESHED and store.unsaved_refresh is None
        else:
            with pytest.raises(TokenRefreshUnavailableError, match="is stopping"):
                await asyncio.wait_for(refreshing, timeout=30)
            assert store.holds == SIGNED_IN_WITH
        assert store.sent == 0
    finally:
        machine.state.close("stopped")


@pytest.mark.asyncio
async def test_a_refresh_that_may_not_be_sent_says_so_and_leaves_the_sign_in_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _SlowToRead(monkeypatch)
    store.read.set()
    flow = auth.OAuthFlow(_config(tmp_path), store, may_send=lambda: False)  # type: ignore[arg-type]

    with pytest.raises(auth.RefreshNotSentError):
        await flow.refresh_token()

    assert store.sent == 0
    assert store.holds == SIGNED_IN_WITH and store.unsaved_refresh is None


class _Start:
    """`start` as the command runs it, to its end: with a keychain the
    machine's daemon signs in from, that daemon for the test to reach, and
    chats that connect to nothing."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.config = _config(tmp_path)
        self.where = local_state.folder(self.config)
        self.keychain = _Keychain()
        self.platform = _Platform(monkeypatch)
        self.daemons: list[ShimDaemon] = []
        self.task: asyncio.Future[int] | None = None
        run, start = ShimDaemon.run, self

        async def run_the_machines(daemon: ShimDaemon) -> None:
            if daemon._machine_daemon is not None:
                await asyncio.Future()
            start.daemons.append(daemon)
            await run(daemon)

        def audit(config: ShimConfig) -> AuditWriter:
            return AuditWriter(config.audit_log_path, b"a" * 32, machine_id="machine-1")

        monkeypatch.setattr(ShimDaemon, "run", run_the_machines)
        monkeypatch.setattr(ShimDaemon, "_build_audit_writer", staticmethod(audit))
        monkeypatch.setattr(
            "autogpt_local_executor.auth.KeychainTokenStore", lambda _config: self.keychain
        )
        # In whichever way this one is run: a test that means one sets it.
        monkeypatch.delenv("AUTOGPT_SHIM_SUPERVISOR", raising=False)

    async def connected(self) -> ShimDaemon:
        self.task = asyncio.ensure_future(cli._cmd_start(self.config))
        await self.platform.connected(1)
        [daemon] = self.daemons
        return daemon

    async def refreshing(self, whose: str, tmp_path: Path) -> asyncio.Future[str | None]:
        """A refresh of the sign-in that is under way when this returns,
        for a connection of the machine's own or of a chat's."""
        [daemon] = self.daemons
        refreshes = daemon
        if whose == "a chat's":
            await daemon._start_child_session(_a_chat(tmp_path))
            refreshes = daemon._child_sessions["session-1"].daemon
        return asyncio.ensure_future(
            refreshes._get_access_token(refresh_on_fail=True, rejected_token=SIGNED_IN_WITH)
        )

    def stop(self, how: str) -> None:
        assert self.task is not None
        if how == "asked for through its folder":
            local_state.ask_to_stop(self.where, os.getpid())
        else:
            # What `start` has SIGTERM do, and what Ctrl+C does: no signal
            # is sent here, since Windows has none to send.
            self.task.cancel()

    async def end(self, *others: asyncio.Future[Any] | None) -> None:
        """What the loop does as it closes behind `start`: cancel whatever
        is left."""
        left = [refresh for daemon in self.daemons for refresh in daemon._refreshes]
        left += [task for task in (*others, self.task) if task is not None]
        for task in left:
            task.cancel()
        await asyncio.gather(*left, return_exceptions=True)


HOW_IT_IS_STOPPED = ["asked for through its folder", "its service manager's signal"]
# How long the daemon's end waits for a refresh, by what is stopping it.
REFRESH_END_TIMES = (
    "REFRESH_END_SECONDS",
    "LAUNCHD_REFRESH_END_SECONDS",
    "ASKED_REFRESH_END_SECONDS",
)


@pytest.mark.asyncio
@pytest.mark.parametrize("how", HOW_IT_IS_STOPPED)
@pytest.mark.parametrize("whose", ["the machine's own", "a chat's"])
async def test_a_stop_waits_for_the_answer_to_a_refresh_of_the_sign_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    whose: str,
    how: str,
) -> None:
    """The refresh token has been sent and the answer hasn't come when the
    daemon is stopped: by the tray program, through the state's folder, or
    by its service manager's signal. The platform may have replaced the
    token already, and only the answer holds the new sign-in. The task
    that waits for it is cancelled when `start` returns and the loop
    closes, so `start` does not return before the answer has come and is
    stored: the next start then finds a sign-in that is good."""
    caplog.set_level(logging.INFO, logger=daemon_module.logger.name)
    start = _Start(tmp_path, monkeypatch)
    exchange = _Exchange(monkeypatch)
    # However long the wait may be: a test run that stalls must not use it up.
    for seconds in REFRESH_END_TIMES:
        monkeypatch.setattr(daemon_module, seconds, 3600.0)
    write = local_state.write_file
    held_at_the_last_word: list[str] = []

    def notes_the_last_word(path: Path, data: bytes) -> None:
        if path.name == "status.json" and b'"stopped"' in data:
            held_at_the_last_word.append(start.keychain.holds)
        write(path, data)

    monkeypatch.setattr(local_state, "write_file", notes_the_last_word)
    refreshing: asyncio.Future[str | None] | None = None
    try:
        await start.connected()
        refreshing = await start.refreshing(whose, tmp_path)
        await asyncio.wait_for(exchange.sent.wait(), timeout=30)
        running = start.task
        assert running is not None

        start.stop(how)

        await _until(
            lambda: running.done() or WAITS_FOR_THE_ANSWER in caplog.text,
            "the daemon stopped, or said that it waits for the answer",
        )
        assert not running.done(), "`start` returned with the answer still on its way"
        assert start.keychain.holds == SIGNED_IN_WITH and held_at_the_last_word == []

        exchange.answered.set()

        assert await asyncio.wait_for(running, timeout=30) == 0
        assert exchange.times == 1 and STOPS_WITHOUT_IT not in caplog.text
        assert await asyncio.wait_for(refreshing, timeout=30) == REFRESHED
    finally:
        await start.end(refreshing)

    # Stored by the time the daemon said that it had stopped, which is
    # what whatever waits for it goes by.
    assert start.keychain.holds == REFRESHED and held_at_the_last_word == [REFRESHED]
    last = local_state.read(start.where)
    assert last is not None and (last.phase, last.why, last.live) == (STOPPED, "stopped", False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("how", "supervisor", "bound"),
    [
        ("asked for through its folder", None, "ASKED_REFRESH_END_SECONDS"),
        ("its service manager's signal", None, "REFRESH_END_SECONDS"),
        ("its service manager's signal", "systemd", "REFRESH_END_SECONDS"),
        ("its service manager's signal", "launchd", "LAUNCHD_REFRESH_END_SECONDS"),
    ],
)
async def test_a_refresh_that_is_never_answered_holds_a_stop_only_for_its_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    how: str,
    supervisor: str | None,
    bound: str,
) -> None:
    """A platform that took the request and went quiet must not keep this
    computer's connection from stopping. The wait has the time an exchange
    may take, and less where whatever stops the daemon ends its process
    sooner: launchd, and the tray program, which asks through the state's
    folder. Past it the daemon stops, as it did without the wait."""
    caplog.set_level(logging.INFO, logger=daemon_module.logger.name)
    start = _Start(tmp_path, monkeypatch)
    exchange = _Exchange(monkeypatch)
    if supervisor is not None:
        monkeypatch.setenv("AUTOGPT_SHIM_SUPERVISOR", supervisor)
    # Only the time that is this stop's is short: with another's, the stop
    # would be held for an hour.
    for seconds in REFRESH_END_TIMES:
        monkeypatch.setattr(daemon_module, seconds, 0.05 if seconds == bound else 3600.0)
    refreshing: asyncio.Future[str | None] | None = None
    try:
        await start.connected()
        refreshing = await start.refreshing("the machine's own", tmp_path)
        await asyncio.wait_for(exchange.sent.wait(), timeout=30)
        running = start.task
        assert running is not None

        start.stop(how)

        assert await asyncio.wait_for(running, timeout=30) == 0
        # It waited, for its time and no longer, and said what that may cost.
        assert WAITS_FOR_THE_ANSWER in caplog.text
        # Its time, less what the stop had taken by then where that is counted.
        waited = re.search(rf"not answered within (\S+) s; {STOPS_WITHOUT_IT}", caplog.text)
        assert waited is not None and 0 <= float(waited[1]) <= 0.05
        assert "`autogpt-shim auth` then has to be run again" in caplog.text
        assert exchange.times == 1 and not refreshing.done()
        assert start.keychain.holds == SIGNED_IN_WITH
    finally:
        await start.end(refreshing)

    last = local_state.read(start.where)
    assert last is not None and (last.phase, last.why, last.live) == (STOPPED, "stopped", False)


@pytest.mark.asyncio
async def test_a_stop_with_no_refresh_under_way_waits_for_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One that was answered before the stop came is nothing to wait for."""
    caplog.set_level(logging.INFO, logger=daemon_module.logger.name)
    start = _Start(tmp_path, monkeypatch)
    exchange = _Exchange(monkeypatch)
    exchange.answered.set()
    refreshing: asyncio.Future[str | None] | None = None
    try:
        daemon = await start.connected()
        refreshing = await start.refreshing("the machine's own", tmp_path)
        assert await asyncio.wait_for(refreshing, timeout=30) == REFRESHED
        assert not daemon._refreshes
        running = start.task
        assert running is not None

        start.stop("asked for through its folder")

        assert await asyncio.wait_for(running, timeout=30) == 0
        assert WAITS_FOR_THE_ANSWER not in caplog.text
    finally:
        await start.end(refreshing)


@pytest.mark.asyncio
@pytest.mark.skipif(
    sys.platform == "win32",
    reason="asyncio has no signal handlers on Windows, and `start` sets none there",
)
async def test_a_service_managers_signal_ends_the_run_before_its_session_has_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The signal cancels the run, and the cancel is only seen once the
    session has closed, which takes as long as its requests take to be let
    go. A chat's refresh asked for in between would be sent under a daemon
    that is on its way out, and the service manager's time, which runs
    from the signal, would be counted from too late. So `start` says the
    run is ending as the signal comes."""
    import signal

    start = _Start(tmp_path, monkeypatch)
    try:
        daemon = await start.connected()
        running = start.task
        assert running is not None and not daemon._ending
        before_the_cancel: list[bool] = []
        end = ShimDaemon._end_from_here

        def ends(ending: ShimDaemon) -> None:
            before_the_cancel.append(running.cancelling() == 0)
            end(ending)

        monkeypatch.setattr(ShimDaemon, "_end_from_here", ends)
        # `start` took the signal over, or sending it would end the tests.
        assert signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL

        os.kill(os.getpid(), signal.SIGTERM)

        assert await asyncio.wait_for(running, timeout=30) == 0
        assert before_the_cancel[0], "said only once the cancel had closed the session"
        assert daemon._ending
    finally:
        await start.end()


@pytest.mark.parametrize(
    ("stopped_by", "limit"),
    [
        ("asked for through its folder", "ASKED_REFRESH_END_SECONDS"),
        ("launchd", "LAUNCHD_REFRESH_END_SECONDS"),
    ],
)
def test_what_the_stop_has_taken_already_comes_off_the_wait_for_a_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stopped_by: str, limit: str
) -> None:
    """Whatever ends the process counts its time from the stop, and a stop
    can spend some of it before the wait begins (requests drained, chats
    closed). The wait is what is left, down to none."""
    machine = _Machine(tmp_path, monkeypatch)
    daemon = machine.daemon
    try:
        most = getattr(daemon_module, limit)
        if stopped_by == "launchd":
            monkeypatch.setenv("AUTOGPT_SHIM_SUPERVISOR", "launchd")
        else:
            monkeypatch.delenv("AUTOGPT_SHIM_SUPERVISOR", raising=False)
            daemon._stop_was_asked_here = True
        now = 1000.0
        monkeypatch.setattr(daemon_module.time, "monotonic", lambda: now)

        daemon._end_from_here()
        assert daemon._refresh_end_seconds() == most
        now += 2.0
        # A second look at the end (the clean-up's) does not start the count again.
        daemon._end_from_here()
        assert daemon._refresh_end_seconds() == most - 2.0
        now += most
        assert daemon._refresh_end_seconds() == 0.0
    finally:
        machine.state.close("stopped")


def test_where_nothing_ends_the_process_the_wait_is_an_exchanges_whole_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    machine = _Machine(tmp_path, monkeypatch)
    daemon = machine.daemon
    try:
        monkeypatch.delenv("AUTOGPT_SHIM_SUPERVISOR", raising=False)
        now = 1000.0
        monkeypatch.setattr(daemon_module.time, "monotonic", lambda: now)
        daemon._end_from_here()
        now += 600.0

        assert daemon._refresh_end_seconds() == daemon_module.REFRESH_END_SECONDS
    finally:
        machine.state.close("stopped")


@pytest.mark.asyncio
async def test_a_refresh_that_waits_behind_another_when_the_stop_is_decided_sends_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two connections were refused at once. One refresh has its request
    sent, the other waits for the lock. The stop waits for the first's
    answer; the second, whose turn comes under a daemon that is ending,
    sends nothing and does not hold the stop."""
    machine = _Machine(tmp_path, monkeypatch)
    daemon = machine.daemon
    exchange = _Exchange(monkeypatch)
    run = daemon._run_task = asyncio.ensure_future(asyncio.sleep(3600))
    refreshes: list[asyncio.Future[str | None]] = []
    try:
        for _ in range(2):
            refreshes.append(
                asyncio.ensure_future(
                    daemon._get_access_token(refresh_on_fail=True, rejected_token=SIGNED_IN_WITH)
                )
            )
        await asyncio.wait_for(exchange.sent.wait(), timeout=30)
        assert exchange.times == 1 and len(daemon._refreshes) == 2

        await daemon._do_as_asked(machine.state, _decides_to_stop("asked for"))
        exchange.answered.set()
        outcomes = await asyncio.wait_for(
            asyncio.gather(*refreshes, return_exceptions=True), timeout=30
        )

        assert exchange.times == 1, "the one behind was sent under a daemon that is stopping"
        assert sum(isinstance(outcome, TokenRefreshUnavailableError) for outcome in outcomes) == 1
        assert not daemon._refreshes
    finally:
        exchange.answered.set()
        run.cancel()
        await asyncio.gather(run, *refreshes, return_exceptions=True)
        machine.state.close("stopped")


def test_the_wait_for_a_refresh_fits_inside_what_ends_the_daemons_process() -> None:
    """Each of them ends the process the hard way when its time is up, and
    the answer is lost then just the same: the wait has to be over first,
    with time left for the rest of the stop. The service managers' times
    are their defaults, which stand for as long as the entries `install`
    writes name no other."""
    from autogpt_local_executor.tray import app

    templates = Path(daemon_module.__file__).parent / "templates"
    unit = (templates / "systemd.service.template").read_text(encoding="utf-8")
    agent = (templates / "launchd.plist.template").read_text(encoding="utf-8")

    # A terminal, and systemd (TimeoutStopSec, 90 s): an exchange's whole time.
    assert daemon_module.REFRESH_END_SECONDS == auth.EXCHANGE_SECONDS
    assert "TimeoutStopSec" not in unit and daemon_module.REFRESH_END_SECONDS < 90
    # launchd (ExitTimeOut, 20 s).
    assert "ExitTimeOut" not in agent and daemon_module.LAUNCHD_REFRESH_END_SECONDS < 20
    # The tray program, from its first ask, which the daemon sees a tick later.
    asked = local_state.TICK_SECONDS + daemon_module.ASKED_REFRESH_END_SECONDS
    assert asked < app.STOP_SECONDS
    # And never longer than where nothing ends the process.
    assert (
        daemon_module.ASKED_REFRESH_END_SECONDS
        < daemon_module.LAUNCHD_REFRESH_END_SECONDS
        < daemon_module.REFRESH_END_SECONDS
    )


# ── The command line ─────────────────────────────────────────────────────────


def _run(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: ShimConfig,
    *arguments: str,
) -> str:
    monkeypatch.setattr(sys, "argv", ["autogpt-shim", *arguments])
    monkeypatch.setattr(cli, "_build_config", lambda _args: config)
    capsys.readouterr()
    cli.main()
    return capsys.readouterr().out


def test_status_shows_no_command_counts_once_the_daemon_has_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _config(tmp_path)
    monkeypatch.setattr(cli, "_asked_of_the_service_manager", lambda: (False, False))
    state = DaemonState.open(config)
    try:
        state.set(CONNECTED, signed_in=True)
        state.set_command_load(2, 1, 91.0, 80)
        state._put(state._payload())
        assert "Commands: 2 running, 1 waiting" in _run(monkeypatch, capsys, config, "status")
    finally:
        state.close("signed_out")

    said = _run(monkeypatch, capsys, config, "status")
    assert "This computer: Not signed in." in said
    assert "running" not in said and "waiting" not in said


def test_status_says_whether_the_computer_is_connected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Nothing set: a connected computer has computer use and commands on.
    config = _config(tmp_path)
    where = local_state.folder(config)

    assert "This computer: Not running." in _run(monkeypatch, capsys, config, "status")
    # Asking makes nothing.
    assert not where.exists()

    state = DaemonState.open(config)
    try:
        state.set(CONNECTED, signed_in=True)
        state.work_started()
        state._put(state._payload())
        said = _run(monkeypatch, capsys, config, "status")
        assert "This computer: A chat is using this computer." in said
        assert "Signed in: yes" in said and "Computer use: on" in said
        assert "Commands: on" in said
    finally:
        state.close("signed_out")

    said = _run(monkeypatch, capsys, config, "status")
    assert "This computer: Not signed in." in said


@pytest.mark.parametrize(
    ("off", "says"),
    [
        ({"enable_computer_use": False}, ["  Computer use: off", "  Commands: on"]),
        ({"enable_shell": False}, ["  Computer use: on", "  Commands: off"]),
        (
            {"enable_computer_use": False, "enable_shell": False},
            ["  Computer use: off", "  Commands: off"],
        ),
    ],
)
def test_status_says_which_of_the_two_is_turned_off(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    off: dict[str, bool],
    says: list[str],
) -> None:
    config = _config(tmp_path, **off)
    state = DaemonState.open(config)
    try:
        state.set(CONNECTED, signed_in=True)
        state._put(state._payload())
        said = _run(monkeypatch, capsys, config, "status").splitlines()
    finally:
        state.close("stopped")

    assert [line for line in said if line.startswith(("  Computer use", "  Commands"))] == says


@pytest.mark.parametrize("problem", sorted(local_state.NO_COMPUTER_USE))
def test_status_says_why_computer_use_that_is_on_is_not_working(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    problem: str,
) -> None:
    """The computer is connected, for files and commands: `status` says
    so, and says of computer use why it isn't working and what to do."""
    config = _config(tmp_path)
    state = DaemonState.open(config)
    try:
        state.set(CONNECTED, signed_in=True)
        state.computer_use_works(problem)
        state._put(state._payload())
        said = _run(monkeypatch, capsys, config, "status")
        assert f"  {local_state.NO_COMPUTER_USE[problem]}\n" in said
        assert "Computer use: on" not in said and "Commands: on" in said
        assert "This computer: Connected since" in said

        # And nothing of it once it works.
        state.computer_use_works()
        state._put(state._payload())
        assert "Computer use: on" in _run(monkeypatch, capsys, config, "status")
    finally:
        state.close("stopped")


def test_what_a_daemon_says_of_the_two_is_read_back(tmp_path: Path) -> None:
    state = DaemonState(tmp_path, computer_use=True, commands=False)
    state.set(CONNECTED, signed_in=True)
    state.computer_use_works("missing")
    state._put(state._payload())

    read = local_state.read(tmp_path)
    assert read is not None
    assert (read.computer_use, read.commands, read.computer_use_problem) == (True, False, "missing")

    # Said once: saying the same again is no change to write.
    state._changed = False
    state.computer_use_works("missing")
    assert state._changed is False
    state.computer_use_works()
    assert state._changed is True


def test_a_state_from_before_commands_were_said_is_not_read_as_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A daemon of an earlier version said nothing of commands, and ran
    them where it was started with them (`--enable-shell`). Its state was
    read as "commands off": `status`, and the tray's menu for a connection
    something else started, said off of commands that ran. What isn't
    said is shown as on: what may run is never shown as off.

    Nothing is made of the reason computer use is not working, which such
    a state doesn't have either: none said is none."""
    config = _config(tmp_path)
    state = DaemonState.open(config)
    try:
        state.set(CONNECTED, signed_in=True)
        held = json.loads(state._payload())
        del held["commands"], held["computer_use_problem"]
        (state.where / "status.json").write_bytes(json.dumps(held).encode("utf-8"))

        read = local_state.read(state.where)
        assert read is not None and read.commands is True and read.computer_use_problem is None
        said = _run(monkeypatch, capsys, config, "status")
        assert "  Commands: on\n" in said and "  Computer use: on\n" in said
    finally:
        state.close("stopped")


@pytest.mark.parametrize(("written", "reads_as"), [(True, True), (False, False), (None, True)])
def test_commands_read_as_off_only_where_the_state_says_so(
    tmp_path: Path, written: bool | None, reads_as: bool
) -> None:
    state = DaemonState(tmp_path, commands=bool(written))
    state.set(CONNECTED, signed_in=True)
    held = json.loads(state._payload())
    held["commands"] = written
    (tmp_path / "status.json").write_bytes(json.dumps(held).encode("utf-8"))

    read = local_state.read(tmp_path)
    assert read is not None and read.commands is reads_as


def test_no_reason_computer_use_is_not_working_names_a_part_of_the_program() -> None:
    for said in local_state.NO_COMPUTER_USE.values():
        assert said.startswith("Computer use is not working: ")
        assert not [
            part
            for part in ("shim", "daemon", "executor", "driver", "token")
            if part in said.lower()
        ]


def test_pause_and_resume_are_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _config(tmp_path)
    where = local_state.folder(config)

    # With none of its daemons running, the pause is said of this address.
    assert f"Paused for {config.platform_url}." in _run(monkeypatch, capsys, config, "pause")
    assert local_state.is_paused(where)
    assert "no connection is made until" in _run(monkeypatch, capsys, config, "status")

    assert "Resumed." in _run(monkeypatch, capsys, config, "resume")
    assert not local_state.is_paused(where)
    # Resuming what isn't paused is no error.
    _run(monkeypatch, capsys, config, "resume")


@pytest.mark.asyncio
async def test_a_pause_that_cant_be_looked_for_is_still_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One bad read of the state folder (a network home that stalls) was
    taken for "not paused", and a paused daemon connected again."""
    state = DaemonState.open(_config(tmp_path))
    look = Path.stat
    fails = False

    def a_folder_that_stalls(self: Path, **how: Any) -> os.stat_result:
        if fails and self.name == "paused":
            raise OSError(5, "Input/output error")
        return look(self, **how)

    monkeypatch.setattr(Path, "stat", a_folder_that_stalls)
    try:
        assert not (await state.tick()).paused
        fails = True
        # Not known to be paused, and not taken for it either.
        assert local_state.pause_set(state.where) is None
        assert not (await state.tick()).paused

        fails = False
        local_state.pause(state.where)
        assert (await state.tick()).paused
        fails = True
        assert (await state.tick()).paused
        assert not local_state.is_paused(state.where)

        fails = False
        local_state.resume(state.where)
        assert not (await state.tick()).paused
    finally:
        state.close("stopped")


@pytest.mark.asyncio
async def test_a_paused_daemon_whose_first_look_cant_tell_does_not_connect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A daemon that starts takes its pause from its first look. One that
    couldn't tell (a network home that isn't up yet) was taken for "not
    paused", and a computer paused before the restart connected."""
    platform = _Platform(monkeypatch)
    machine = _Machine(tmp_path, monkeypatch)
    local_state.pause(machine.where)
    monkeypatch.setattr(local_state, "TICK_SECONDS", 0.01)
    monkeypatch.setattr(daemon_module, "TICK_SECONDS", 0.01)
    look = Path.stat
    failed = 0

    def a_folder_that_isnt_up_yet(self: Path, **how: Any) -> os.stat_result:
        nonlocal failed
        if self.name == "paused" and failed < 2:
            failed += 1
            raise OSError(5, "Input/output error")
        return look(self, **how)

    monkeypatch.setattr(Path, "stat", a_folder_that_isnt_up_yet)
    went_by: list[bool] = []
    do_as_asked = machine.daemon._do_as_asked

    async def what_it_went_by(state: DaemonState, asked: Asked) -> None:
        went_by.append(asked.paused)
        await do_as_asked(state, asked)

    monkeypatch.setattr(machine.daemon, "_do_as_asked", what_it_went_by)
    machine.start()
    try:
        await machine.says(PAUSED)

        # What it first went by, before anything could connect, was a look
        # that could tell: not the first, which couldn't.
        assert failed == 2
        assert went_by[0] is True
        assert platform.sockets == []
    finally:
        await machine.stop()


@pytest.mark.asyncio
async def test_a_stop_taken_by_a_first_look_that_couldnt_tell_is_not_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A daemon that can't tell whether it is paused looks again before it
    connects. A stop is seen by one look only, and the one the first look
    took was dropped for the answer of a later one: the daemon went on."""
    _Platform(monkeypatch)
    machine = _Machine(tmp_path, monkeypatch)
    monkeypatch.setattr(daemon_module, "TICK_SECONDS", 0.01)
    look = Path.stat
    stalls = True

    def a_folder_that_isnt_up_yet(self: Path, **how: Any) -> os.stat_result:
        if stalls and self.name == "paused":
            raise OSError(5, "Input/output error")
        return look(self, **how)

    looks = 0
    tick = machine.state.tick

    async def a_stop_at_the_first_look() -> Asked:
        nonlocal looks, stalls
        looks += 1
        if looks == 1:
            local_state.ask_to_stop(machine.where, os.getpid())
        if looks == 3:
            stalls = False
        return await tick()

    went_by: list[Asked] = []
    do_as_asked = machine.daemon._do_as_asked

    async def what_it_went_by(state: DaemonState, asked: Asked) -> None:
        went_by.append(asked)
        await do_as_asked(state, asked)

    monkeypatch.setattr(Path, "stat", a_folder_that_isnt_up_yet)
    monkeypatch.setattr(machine.state, "tick", a_stop_at_the_first_look)
    monkeypatch.setattr(machine.daemon, "_do_as_asked", what_it_went_by)
    machine.start()
    assert machine.task is not None
    try:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(machine.task, timeout=30)

        # Taken at the first look, and gone by at once: no more looks.
        assert went_by[0].stop is True
        assert looks == 1
    finally:
        await machine.stop()


def test_status_says_when_a_daemon_runs_for_another_address(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`status` without the address a daemon was started with said "Not
    running." of a computer that was connected."""
    other = DaemonState.open(_config(tmp_path, platform_url="https://another.example"))
    try:
        other.set(CONNECTED)
        other._put(other._payload())
        out = _run(monkeypatch, capsys, _config(tmp_path), "status")
    finally:
        other.close("stopped")

    # Not "Not running.", which read as the computer's: of the address
    # that was asked about, by its name, and what the other one says.
    assert "This computer: Not running." not in out
    assert (
        "This computer: Not running for https://backend.agpt.co, the AutoGPT this was asked "
        "about.\n"
        "  1 other `autogpt-shim start` is running on this computer for another AutoGPT "
        "address (Connected since "
    ) in out
    assert "): `status` with the --platform-url or --config it was started with shows it." in out


@pytest.mark.asyncio
async def test_a_stop_while_the_state_is_written_leaves_its_thread_nothing_to_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The daemon's stop cancels the look that is under way, and the cancel
    reaches the answer its thread is to give. Giving it then raised in the
    thread, at every stop that met a write."""
    state = DaemonState(tmp_path)
    writing, let_write = threading.Event(), threading.Event()
    raised: list[BaseException | None] = []
    threads: list[threading.Thread | None] = []

    def a_write_that_takes_a_while(_payload: bytes | None) -> Asked:
        writing.set()
        let_write.wait(30)
        return Asked(paused=False, stop=False)

    def hook(args: threading.ExceptHookArgs) -> None:
        raised.append(args.exc_value)

    monkeypatch.setattr(state, "_look", a_write_that_takes_a_while)
    monkeypatch.setattr(threading, "excepthook", hook)
    look = asyncio.ensure_future(state.tick())
    await asyncio.to_thread(writing.wait, 30)
    threads.extend(
        thread for thread in threading.enumerate() if thread.name == "autogpt-shim-state"
    )

    look.cancel()
    await asyncio.gather(look, return_exceptions=True)
    let_write.set()
    for thread in threads:
        assert thread is not None
        await asyncio.to_thread(thread.join, 30)

    assert threads and raised == []


def test_a_write_that_stalls_doesnt_hold_the_programs_end(tmp_path: Path) -> None:
    """The state is written in a thread. In one of the event loop's own, a
    write to a home folder that stalled kept `asyncio.run` from returning,
    and the interpreter from exiting: a daemon told to stop stayed for as
    long as the stall lasted."""
    program = """
import asyncio, sys, threading
from pathlib import Path
from autogpt_local_executor.local_state import DaemonState

state = DaemonState(Path(sys.argv[1]))
state._look = lambda payload: threading.Event().wait()  # a folder that stalls

async def stop_while_it_writes():
    try:
        await asyncio.wait_for(state.tick(), timeout=0.2)
    except asyncio.TimeoutError:
        print("gave up on the write", flush=True)

asyncio.run(stop_while_it_writes())
print("the loop ended", flush=True)
"""
    ended = subprocess.run(
        [sys.executable, "-c", program, str(tmp_path)],
        capture_output=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )

    assert ended.returncode == 0, ended.stderr
    assert ended.stdout.split("\n")[:2] == ["gave up on the write", "the loop ended"]


def test_a_state_with_a_number_no_process_can_have_is_no_state(tmp_path: Path) -> None:
    where = tmp_path / "state"
    where.mkdir()
    held = {"v": local_state.STATE_VERSION, "pid": 1e400, "written_at": 0, "phase": "connected"}
    (where / "status.json").write_text(
        json.dumps(held).replace("Infinity", "1e400"), encoding="utf-8"
    )

    assert local_state.read(where) is None


def test_pause_says_when_nothing_it_reaches_is_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`pause` said the computer kept no connection whatever ran. With no
    daemon running for this address it says so, and says which address;
    and it says when one runs for another address, which it doesn't
    reach."""
    config = _config(tmp_path)
    monkeypatch.setattr(sys, "argv", ["autogpt-shim", "pause"])
    monkeypatch.setattr(cli, "_build_config", lambda _args: config)
    other = DaemonState.open(_config(tmp_path, platform_url="https://another.example"))
    try:
        capsys.readouterr()
        cli.main()
        said = capsys.readouterr()
    finally:
        other.close("stopped")

    assert f"Paused for {config.platform_url}." in said.out
    assert "No `autogpt-shim start` is running for it now" in said.out
    assert "1 other `autogpt-shim start` is running" in said.err
    # It runs; whether it is connected, this pause can't tell (it isn't).
    assert "which this pause doesn't reach" in said.err and "connected" not in said.err

    # With its own daemon running, and no other, it says what it did before.
    mine = DaemonState.open(config)
    try:
        cli.main()
        said = capsys.readouterr()
    finally:
        mine.close("stopped")
    # Its state still says what it said before the pause: nothing is said
    # to be closed that the daemon hasn't closed yet.
    assert "Paused. The running `autogpt-shim start` closes its connection" in said.out
    assert "keeps no connection" not in said.out and not said.err


def test_pause_that_cant_be_written_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _config(tmp_path)

    def refused(_where: Path) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(local_state, "pause", refused)
    monkeypatch.setattr(sys, "argv", ["autogpt-shim", "pause"])
    monkeypatch.setattr(cli, "_build_config", lambda _args: config)

    with pytest.raises(SystemExit) as failed:
        cli.main()

    assert failed.value.code == 1
    said = capsys.readouterr()
    assert "Could not pause" in said.err and "Traceback" not in said.err + said.out


def test_status_doesnt_say_a_legacy_session_is_not_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A legacy session's daemon keeps no state, and `status` said "Not
    running." of one that was connected."""
    out = _run(monkeypatch, capsys, _config(tmp_path, session_id="session-1"), "status")

    assert "Not running." not in out
    assert "a legacy session's connection is not reported here" in out


def test_status_of_a_legacy_session_says_nothing_of_the_persistent_daemons_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With a persistent daemon paused for the same address, `status` of a
    legacy session said no connection is made until `resume`: its own
    connection ignores that pause, and `resume` with its settings refuses."""
    persistent = DaemonState.open(_config(tmp_path))
    try:
        persistent.set(CONNECTED, signed_in=True)
        persistent._put(persistent._payload())
        local_state.pause(persistent.where)
        legacy = _run(monkeypatch, capsys, _config(tmp_path, session_id="session-1"), "status")
        own = _run(monkeypatch, capsys, _config(tmp_path), "status")
    finally:
        persistent.close("stopped")

    for said_of_the_daemon in ("Paused:", "Signed in:", "Computer use:"):
        assert said_of_the_daemon not in legacy, said_of_the_daemon
        assert said_of_the_daemon in own, said_of_the_daemon


@pytest.mark.parametrize("command", ["pause", "resume"])
def test_pause_refuses_a_legacy_session_it_has_no_hold_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    """A legacy session's daemon looks for no pause. `pause` said the
    computer kept no connection, while that daemon went on working."""
    config = _config(tmp_path, session_id="session-1")
    local_state.pause(local_state.folder(_config(tmp_path)))

    with pytest.raises(SystemExit) as refused:
        _run(monkeypatch, capsys, config, command)

    assert refused.value.code == 1
    assert "legacy session" in capsys.readouterr().err
    # Neither set nor cleared.
    assert local_state.is_paused(local_state.folder(config))


# ── A keychain that asks a person first ──────────────────────────────────────

_WAITS_FOR_THE_KEYCHAIN = (
    "Waiting for the keychain, which may be asking on this computer's screen whether AutoGPT "
    "may use it. AutoGPT connects once that is answered."
)


@pytest.mark.parametrize("phase", [STARTING, CONNECTING])
def test_a_daemon_that_waits_for_the_keychain_is_said_to(phase: str) -> None:
    said = local_state.describe(_state(phase, why=local_state.KEYCHAIN))

    assert said == _WAITS_FOR_THE_KEYCHAIN == local_state.WHY[local_state.KEYCHAIN]
    assert not any(part in said.lower() for part in PARTS)
    # Its word is of a daemon that runs: one that is gone is not running.
    assert local_state.describe(_state(phase, why=local_state.KEYCHAIN, live=False)) == (
        "Not running."
    )


def test_a_read_of_the_keychain_on_the_daemons_own_thread_is_said_and_the_state_kept_young(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """macOS asks on the screen before one build reads a keychain item
    another build wrote, and the read lasts as long as the person takes.
    The daemon makes its first read as it is built, on its own thread,
    before anything writes its state again: ten seconds into the question
    `status` said "Not running." of a daemon that ran."""
    monkeypatch.setattr(local_state, "HEARTBEAT_SECONDS", 0.01)
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "own"))
    state = DaemonState.open(_config(tmp_path))
    try:
        with state.reading_the_keychain():
            first = local_state.read(state.where)
            assert first is not None
            assert (first.phase, first.why, first.live) == (STARTING, local_state.KEYCHAIN, True)
            # Nothing of the daemon runs here but the read: the state is
            # written again all the same, for as long as it lasts.
            deadline = time.monotonic() + 30
            while True:
                later = local_state.read(state.where)
                if later is not None and later.written_at > first.written_at:
                    break
                assert time.monotonic() < deadline, "the state was not written again"
                time.sleep(0.01)
            assert (later.phase, later.why, later.live) == (STARTING, local_state.KEYCHAIN, True)
        # Answered: it is starting, as it was, and nothing is left writing.
        after = local_state.read(state.where)
        assert after is not None and (after.phase, after.why) == (STARTING, None)
        assert not [
            thread
            for thread in threading.enumerate()
            if thread.name == "autogpt-shim-keychain-wait"
        ]
    finally:
        state.close("stopped")


def test_what_keeps_the_state_young_writes_nothing_after_the_daemons_last_word(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A daemon that is told to stop while its first read of the keychain
    lasts says its last word. What keeps the state young meanwhile goes
    through the state's one writer, which writes nothing once the daemon
    has closed: a write of its own could land on top of that word, or
    beside the one that wrote it."""
    monkeypatch.setattr(local_state, "HEARTBEAT_SECONDS", 0.01)
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "own"))
    state = DaemonState.open(_config(tmp_path))
    written: list[bytes] = []
    asked: list[bytes] = []
    through = state._write

    def one_writer(payload: bytes) -> None:
        asked.append(payload)
        through(payload)

    with state.reading_the_keychain():
        state.close("stopped")
        last_word = (state.where / "status.json").read_bytes()
        monkeypatch.setattr(state, "_put", written.append)
        monkeypatch.setattr(state, "_write", one_writer)
        # Until what keeps it young has come round again, at least once.
        deadline = time.monotonic() + 30
        while not asked and not written:
            assert time.monotonic() < deadline, "nothing came round to write the state again"
            time.sleep(0.01)

    # It asked to write, while the read lasted and once more at its end,
    # and nothing was written.
    assert len(asked) >= 2
    assert written == []
    assert (state.where / "status.json").read_bytes() == last_word
    said = local_state.read(state.where)
    assert said is not None and said.phase == STOPPED


def test_the_keychain_is_given_as_the_reason_only_while_starting_or_connecting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "own"))
    state = DaemonState.open(_config(tmp_path))
    try:
        state.set(CONNECTING, why="retrying")
        state.waits_for_the_keychain(True)
        assert state._fields["why"] == local_state.KEYCHAIN
        # Answered, the reason it gave before stands again.
        state.waits_for_the_keychain(False)
        assert (state._fields["phase"], state._fields["why"]) == (CONNECTING, "retrying")

        # A reason given meanwhile is not taken back by the answer.
        state.waits_for_the_keychain(True)
        state.set(CONNECTED)
        state.waits_for_the_keychain(False)
        assert (state._fields["phase"], state._fields["why"]) == (CONNECTED, None)
        # A daemon that is connected is connected, whatever it reads.
        state.waits_for_the_keychain(True)
        assert state._fields["why"] is None
    finally:
        state.close("stopped")


class _AKeychainThatAsksFirst:
    """A keychain that hands the sign-in over once somebody answered."""

    def __init__(self) -> None:
        self.asked = asyncio.Event()
        self.answered = asyncio.Event()

    async def get_access_token(self) -> str:
        self.asked.set()
        await self.answered.wait()
        return SIGNED_IN_WITH


@pytest.mark.asyncio
async def test_a_sign_in_the_keychain_is_slow_to_hand_over_is_what_the_daemon_says_it_waits_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After an update the sign-in in the keychain was stored by another
    build, and macOS asks before this one reads it. That read does not
    hold the daemon's event loop, so the state stayed young and said
    "Connecting" for as long as the question stood."""
    monkeypatch.setattr(daemon_module, "KEYCHAIN_SAID_AFTER_SECONDS", 0.01)
    platform = _Platform(monkeypatch)
    machine = _Machine(tmp_path, monkeypatch)
    keychain = _AKeychainThatAsksFirst()
    machine.daemon.token_store = keychain
    machine.start()
    try:
        await keychain.asked.wait()

        def waits() -> bool:
            read = local_state.read(machine.where)
            return read is not None and read.live and read.why == local_state.KEYCHAIN

        await _until(waits, "the daemon says it waits for the keychain")
        waiting = local_state.read(machine.where)
        assert waiting is not None and waiting.phase in (STARTING, CONNECTING)
        assert local_state.describe(waiting) == _WAITS_FOR_THE_KEYCHAIN

        keychain.answered.set()
        await platform.connected(1)
        connected = await machine.says(CONNECTED)
        assert connected.why is None
    finally:
        keychain.answered.set()
        await machine.stop()


@pytest.mark.asyncio
async def test_start_says_it_waits_for_the_keychain_while_the_daemon_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Building the daemon reads the audit log's key from the keychain.
    What the state says while that read lasts is what `status` and
    `connect` read while macOS asks its question."""
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "own"))
    config = _config(tmp_path)
    where = local_state.folder(config)
    said: dict[str, State | None] = {}

    class Built:
        def __init__(self, **_given: Any) -> None:
            said["while it is built"] = local_state.read(where)

        async def run(self) -> None:
            said["once it runs"] = local_state.read(where)

    monkeypatch.setattr(daemon_module, "ShimDaemon", Built)

    assert await cli._cmd_start(config) == 0

    built, runs = said["while it is built"], said["once it runs"]
    assert built is not None and (built.phase, built.why, built.live) == (
        STARTING,
        local_state.KEYCHAIN,
        True,
    )
    assert runs is not None and (runs.phase, runs.why) == (STARTING, None)


def test_status_says_that_the_keychain_is_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _config(tmp_path)
    state = DaemonState.open(config)
    try:
        with state.reading_the_keychain():
            said = _run(monkeypatch, capsys, config, "status")
    finally:
        state.close("stopped")

    assert f"This computer: {_WAITS_FOR_THE_KEYCHAIN}\n" in said
    assert "Not running" not in said
