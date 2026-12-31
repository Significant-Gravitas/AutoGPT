"""Commands wait for their turn, in a line that every chat on a computer shares.

They used to run in their chat's request slots and the machine's, four of
each. Four long commands held all of them, so the next one was told "busy"
after ten seconds, and so was a chat that only wanted to read a file.

Here: how long a command may wait, which the platform has to know, as it waits
for the answer; what a command that waits or runs holds, and what it leaves to
the other requests; and calling one off that has not started.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from autogpt_local_executor import daemon as daemon_module
from autogpt_local_executor import handlers as handlers_module
from autogpt_local_executor.audit import AuditWriter
from autogpt_local_executor.config import ShimConfig
from autogpt_local_executor.daemon import MachineSlots, ShimDaemon
from autogpt_local_executor.protocol import (
    CancelCommandMessage,
    CancelCommandPayload,
    ExecuteCommandMessage,
    ExecuteCommandPayload,
    FileReadMessage,
    FileReadPayload,
    HelloAckMessage,
    HelloAckPayload,
    dump_message,
    now_ts,
)

# Long enough for a slow runner; nothing here waits for it unless it hangs.
PATIENCE = 30


class _Socket:
    """What a chat's connection sent, but for its STATUS frames."""

    def __init__(self) -> None:
        self.frames: list[dict[str, Any]] = []
        self.answered = asyncio.Condition()

    async def send(self, raw: str) -> None:
        frame = json.loads(raw)
        if frame["type"] == "STATUS":
            return
        async with self.answered:
            self.frames.append(frame)
            self.answered.notify_all()

    async def close(self, **_: Any) -> None:
        pass

    def to(self, request: str) -> list[dict[str, Any]]:
        return [frame for frame in self.frames if frame["id"] == request]

    async def answer_to(self, request: str) -> dict[str, Any]:
        async with asyncio.timeout(PATIENCE), self.answered:
            await self.answered.wait_for(lambda: self.to(request))
        [answer] = self.to(request)
        return answer


class _Computer:
    """A computer's daemon and its chats, without a platform: each chat gets
    its frames as if they had come in, and answers on its own socket."""

    def __init__(self, folder: Path, **settings: Any) -> None:
        self.folder = folder
        self.config = ShimConfig(
            allowed_root=folder,
            audit_log_path=folder.parent / "audit.log",
            machine_id="test-machine",
            **settings,
        )
        self.audit = AuditWriter(path=self.config.audit_log_path, audit_key=b"a" * 32)
        self.machine = ShimDaemon(self.config, token_store=object(), audit=self.audit)
        self.chats: list[ShimDaemon] = []

    @property
    def line(self) -> Any:
        return self.machine._command_handler._concurrency

    @property
    def slots(self) -> MachineSlots:
        slots = self.machine._machine_work_semaphore
        assert isinstance(slots, MachineSlots)
        return slots

    def chat(self) -> tuple[ShimDaemon, _Socket]:
        config = self.config.model_copy(deep=True)
        config.session_id = f"chat-{len(self.chats)}"
        chat = ShimDaemon(
            config, token_store=object(), audit=self.audit, machine_work_semaphore=self.slots
        )
        chat._machine_daemon = self.machine
        chat._semaphore = asyncio.Semaphore(config.max_concurrent)
        chat._granted_capabilities = frozenset({"shell", "files", "command_wait"})
        self.machine._command_handler.share_with(chat._command_handler)
        self.chats.append(chat)
        return chat, _Socket()

    async def end(self) -> None:
        for chat in self.chats:
            await chat._cancel_dispatch_tasks()
            await chat._command_handler.close()
        await self.machine._command_handler.close()


@pytest.fixture()
async def computer(tmp_path: Path):
    folder = tmp_path / "workspace"
    folder.mkdir()
    made: list[_Computer] = []

    def make(**settings: Any) -> _Computer:
        made.append(_Computer(folder, **settings))
        return made[-1]

    yield make
    for one in made:
        await one.end()


def _command(request: str, code: str = "print('ran')", **payload: Any) -> str:
    return dump_message(
        ExecuteCommandMessage(
            id=request,
            ts=now_ts(),
            payload=ExecuteCommandPayload(argv=[sys.executable, "-c", code], **payload),
        )
    )


def _until(flag: Path) -> str:
    """A program that runs until the test says so, by making `flag`."""
    return f"import os, time\nwhile not os.path.exists({str(flag)!r}): time.sleep(0.02)"


def _read(request: str, path: Path) -> str:
    return dump_message(
        FileReadMessage(id=request, ts=now_ts(), payload=FileReadPayload(path=str(path)))
    )


def _call_off(request: str) -> str:
    return dump_message(
        CancelCommandMessage(
            id=f"stop {request}", ts=now_ts(), payload=CancelCommandPayload(request_id=request)
        )
    )


async def _comes_true(check: Any) -> None:
    async with asyncio.timeout(PATIENCE):
        while not check():
            await asyncio.sleep(0.01)


# ── How long ─────────────────────────────────────────────────────────────────


class _Platform:
    """Answers a chat's HELLO, or the computer's own (`session_id=None`), and
    keeps it."""

    def __init__(self, **ack: Any) -> None:
        self.ack = {"session_id": "chat-0", "connection_id": "connection-1", **ack}
        self.hello: dict[str, Any] = {}

    async def send(self, raw: str) -> None:
        self.hello = json.loads(raw)

    async def recv(self) -> str:
        payload = HelloAckPayload(protocol_version="2.0", **self.ack)
        return dump_message(HelloAckMessage(id=self.hello["id"], ts=now_ts(), payload=payload))

    async def close(self, **_: Any) -> None:
        pass


@pytest.mark.parametrize("on", [True, False])
async def test_a_computer_offers_the_wait_with_its_commands(computer: Any, on: bool) -> None:
    chat, _ = computer(enable_shell=on, enable_computer_use=False).chat()
    platform = _Platform(granted_capabilities=["files"])

    await chat._handshake(platform)

    assert ("command_wait" in platform.hello["payload"]["capabilities"]) is on


@pytest.mark.parametrize(
    ("own", "granted", "said", "waits"),
    [
        (30, True, 30, 30),
        (30, True, 12, 12),
        (5, True, 30, 5),
        (0, True, 30, 0),
        # A platform that doesn't wait for a command's turn: as long as it
        # has always waited for a slot, and no longer.
        (30, False, None, 10),
        (30, False, 30, 10),
        (30, True, None, 10),
        (5, False, None, 5),
    ],
)
async def test_a_command_waits_no_longer_than_the_platform_waits_for_it(
    computer: Any, own: int, granted: bool, said: int | None, waits: int
) -> None:
    chat, _ = computer(command_wait_seconds=own, enable_computer_use=False).chat()
    # The connection before allowed next to nothing, which is no word on this one.
    await chat._handshake(
        _Platform(granted_capabilities=["shell", "command_wait"], command_wait_seconds=0)
    )
    assert chat.config.command_wait_seconds == 0

    capabilities = ["files", "shell", *(["command_wait"] if granted else [])]
    await chat._handshake(_Platform(granted_capabilities=capabilities, command_wait_seconds=said))

    assert chat.config.command_wait_seconds == waits


async def test_the_platform_can_lower_how_many_commands_run_and_not_raise_it(
    computer: Any,
) -> None:
    one = computer(enable_computer_use=False)
    grants = ["files", "shell", "directory_browse"]

    for said, at_once in ((2, 2), (4, 4), (50, 4)):
        await one.machine._handshake(
            _Platform(session_id=None, granted_capabilities=grants, max_concurrent=said)
        )
        assert one.line.limit == at_once

    # A chat's connection is no word on the computer's line.
    chat, _ = one.chat()
    await chat._handshake(_Platform(granted_capabilities=["files", "shell"], max_concurrent=1))
    assert one.line.limit == 4


# ── What a command holds ─────────────────────────────────────────────────────


async def test_commands_over_the_limit_wait_and_then_run_in_order(
    computer: Any, tmp_path: Path
) -> None:
    one = computer(max_concurrent_commands=2)
    go, log = tmp_path / "go", tmp_path / "log"
    chats = [one.chat() for _ in range(5)]
    for n, (chat, socket) in enumerate(chats):
        code = f"open({str(log)!r}, 'a').write('{n}\\n')\n" + _until(go)
        await chat._on_frame(socket, _command(f"c{n}", code))
        await _comes_true(lambda: one.line.running + one.line.waiting == n + 1)

    def started() -> list[str]:
        return log.read_text(encoding="utf-8").split() if log.exists() else []

    await _comes_true(lambda: len(started()) == 2)
    assert (one.line.running, one.line.waiting) == (2, 3)
    assert sorted(started()) == ["0", "1"]
    go.touch()

    for n, (_, socket) in enumerate(chats):
        answer = await socket.answer_to(f"c{n}")
        assert answer["type"] == "COMMAND_RESULT", answer
    assert started()[2] in "23"
    assert one.line.running == 0


async def test_long_commands_keep_no_chat_from_its_files(computer: Any, tmp_path: Path) -> None:
    """Every slot there is, the chat's own and the machine's, is free while
    commands run, and while more wait: the reads go through at once."""
    one = computer(max_concurrent=1)
    go = tmp_path / "go"
    (one.folder / "notes.txt").write_text("hello", encoding="utf-8")
    chat, socket = one.chat()
    other, other_socket = one.chat()
    for request in ("runs", "waits"):
        await chat._on_frame(socket, _command(request, _until(go)))
    await _comes_true(lambda: (one.line.running, one.line.waiting) == (1, 1))
    await _comes_true(lambda: not one.slots.locked())

    for reader, its_socket in ((chat, socket), (other, other_socket)):
        await reader._on_frame(its_socket, _read("read", one.folder / "notes.txt"))
        answer = await its_socket.answer_to("read")
        assert answer["type"] == "FILE_CONTENTS", answer
        # Neither command counts in what the chat says it has room for.
        assert answer["pending_capacity"] == 1

    assert (one.line.running, one.line.waiting) == (1, 1)
    assert (chat._pending_requests, chat._queue_depth, chat._in_flight) == (0, 0, 0)
    go.touch()
    for request in ("runs", "waits"):
        assert (await socket.answer_to(request))["type"] == "COMMAND_RESULT"


async def test_a_command_takes_a_machine_slot_to_start(computer: Any) -> None:
    """The look at its folder runs in a worker thread, and one that waits on
    a share that has stopped answering holds that thread for good. The slots
    keep such work, of files and commands together, from taking them all."""
    one = computer(max_concurrent=1)
    chat, socket = one.chat()
    await one.slots.acquire()  # another chat's file, on a share that is away
    await chat._on_frame(socket, _command("c"))
    await _comes_true(lambda: one.line.running == 1)
    await asyncio.sleep(0.1)
    assert socket.frames == []
    assert "c" in chat._waiting_commands

    one.slots.release()

    assert (await socket.answer_to("c"))["type"] == "COMMAND_RESULT"
    # Given back once, though both its start and its end let go of it.
    assert one.slots._taken == 0


async def _direct_session(computer: _Computer) -> ShimDaemon:
    """`start` with a session of its own (`--session-id`): no machine's
    connection is behind it, and so none of the machine's slots."""
    config = computer.config.model_copy(update={"session_id": "chat-0"})
    alone = ShimDaemon(config, token_store=object(), audit=computer.audit)
    assert alone._machine_work_semaphore is None
    await alone._handshake(_Platform(granted_capabilities=["shell", "files"]))
    computer.chats.append(alone)
    return alone


async def test_a_direct_session_runs_its_commands_in_a_line_of_its_own(
    computer: Any, tmp_path: Path
) -> None:
    alone = await _direct_session(computer(max_concurrent_commands=1))
    line, socket, go = alone._command_handler._concurrency, _Socket(), tmp_path / "go"

    await alone._on_frame(socket, _command("first", _until(go)))
    await alone._on_frame(socket, _command("second"))
    await _comes_true(lambda: (line.running, line.waiting) == (1, 1))
    go.touch()

    for request in ("first", "second"):
        assert (await socket.answer_to(request))["type"] == "COMMAND_RESULT"


@pytest.mark.parametrize("direct", [False, True], ids=["two chats", "a direct session"])
async def test_a_share_that_stops_answering_holds_no_more_threads_than_there_are_slots(
    computer: Any, monkeypatch: pytest.MonkeyPatch, direct: bool
) -> None:
    """A thread that waits on one can't be stopped, and a two-core computer has
    six for everything. Four reads and the looks at four commands' folders
    share the slots that such work may take: with a slot for each it would be
    eight, and nothing would be left for the audit log or the folder picker."""
    one = computer()
    (one.folder / "notes.txt").write_text("hello", encoding="utf-8")
    if direct:
        reader = runner = await _direct_session(one)
        reads = runs = _Socket()
    else:
        (reader, reads), (runner, runs) = one.chat(), one.chat()
    # More threads than the eight, or it would be their number that is measured.
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=16))
    answers, stuck, lock = threading.Event(), [0, 0], threading.Lock()
    look = handlers_module.assert_inside_jail

    def look_at_a_share_that_is_away(*args: Any) -> Path:
        with lock:
            stuck[0] += 1
            stuck[1] = max(stuck)
        answers.wait(PATIENCE)
        with lock:
            stuck[0] -= 1
        return look(*args)

    monkeypatch.setattr(handlers_module, "assert_inside_jail", look_at_a_share_that_is_away)
    try:
        for n in range(4):
            await reader._on_frame(reads, _read(f"file {n}", one.folder / "notes.txt"))
            await runner._on_frame(runs, _command(f"command {n}"))
        await _comes_true(lambda: stuck[0] >= 4)
        await asyncio.sleep(0.2)
        assert stuck == [4, 4]
    finally:
        answers.set()

    for n in range(4):
        assert (await reads.answer_to(f"file {n}"))["type"] == "FILE_CONTENTS"
        assert (await runs.answer_to(f"command {n}"))["type"] == "COMMAND_RESULT"
    assert stuck == [0, 4]


@pytest.mark.parametrize(("wait", "others_wait"), [(0.4, 0.05), (0.05, 0.4), (0, 0.4)])
async def test_a_command_that_finds_no_slot_is_told_so_once_its_wait_is_over(
    computer: Any, monkeypatch: pytest.MonkeyPatch, wait: float, others_wait: float
) -> None:
    """Its place in the line and its slot come out of one wait, which is never
    shorter than any other request's for a slot."""
    monkeypatch.setattr(daemon_module, "MACHINE_WORK_WAIT_SECONDS", others_wait)
    one = computer(max_concurrent=1, command_wait_seconds=wait)
    chat, socket = one.chat()
    await one.slots.acquire()
    asked = asyncio.get_running_loop().time()

    await chat._on_frame(socket, _command("c"))
    answer = await socket.answer_to("c")

    assert answer["type"] == "ERROR"
    assert answer["payload"]["details"] == {"reason": "machine_busy"}
    assert asyncio.get_running_loop().time() - asked > 0.35
    assert one.line.running == 0  # and its place is another's


async def test_a_command_that_gets_no_turn_is_told_how_many_run(
    computer: Any, tmp_path: Path
) -> None:
    one = computer(max_concurrent_commands=1, command_wait_seconds=0.2)
    go = tmp_path / "go"
    chat, socket = one.chat()
    await chat._on_frame(socket, _command("runs", _until(go)))
    await _comes_true(lambda: one.line.running == 1)

    await chat._on_frame(socket, _command("too many"))
    answer = await socket.answer_to("too many")

    assert answer["type"] == "ERROR"
    assert answer["payload"]["code"] == "SHIM_OVERLOADED"
    assert answer["payload"]["details"] == {"reason": "command_commands_limit"}
    assert "as many commands as it is set to (1)" in answer["payload"]["message"]
    go.touch()
    assert (await socket.answer_to("runs"))["type"] == "COMMAND_RESULT"


async def test_a_chat_that_sends_no_end_of_commands_fills_no_memory_with_them(
    computer: Any,
) -> None:
    """They count in none of its request slots, so something else has to bound
    how many are held: as many as may start in a minute."""
    one = computer(max_concurrent_commands=1, max_commands_per_minute=3)
    chat, socket = one.chat()
    assert await one.line.acquire() is None
    for n in range(5):
        await chat._on_frame(socket, _command(f"c{n}"))

    assert len(chat._dispatch_tasks) == 3
    for request in ("c3", "c4"):
        answer = await socket.answer_to(request)
        assert answer["payload"]["code"] == "SHIM_OVERLOADED"
        assert answer["payload"]["details"] == {"reason": "command_commands_limit"}
        # Which is no word on its files: the platform holds back every request
        # of a chat that says it has room for none.
        assert answer["pending_capacity"] == one.config.max_concurrent

    one.line.release()
    for n in range(3):
        assert (await socket.answer_to(f"c{n}"))["type"] == "COMMAND_RESULT"


@pytest.mark.parametrize("setting", ["max_concurrent_commands", "command_wait_seconds"])
def test_the_readme_gives_the_settings_defaults(setting: str) -> None:
    """It said ten commands run at once where four did."""
    readme = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
    [row] = [line for line in readme.splitlines() if line.startswith(f"| `{setting}` |")]
    default = ShimConfig.model_fields[setting].default
    assert f"({default:g} by default" in row


# ── Calling one off ──────────────────────────────────────────────────────────


async def test_a_command_called_off_while_it_waits_never_runs(
    computer: Any, tmp_path: Path
) -> None:
    one = computer(max_concurrent_commands=1)
    go, ran = tmp_path / "go", tmp_path / "ran"
    chat, socket = one.chat()
    await chat._on_frame(socket, _command("runs", _until(go)))
    await _comes_true(lambda: one.line.running == 1)
    await chat._on_frame(socket, _command("waits", f"open({str(ran)!r}, 'w')"))
    await _comes_true(lambda: one.line.waiting == 1)

    await chat._on_frame(socket, _call_off("waits"))

    assert (await socket.answer_to("stop waits"))["type"] == "ACK"
    answer = await socket.answer_to("waits")
    assert answer["type"] == "ERROR"
    assert answer["payload"]["details"] == {"reason": "called_off"}
    assert one.line.waiting == 0
    # The one before it goes on, and the next one gets its turn.
    await chat._on_frame(socket, _command("next"))
    go.touch()
    for request in ("runs", "next"):
        assert (await socket.answer_to(request))["type"] == "COMMAND_RESULT"
    assert not ran.exists()
    assert one.line.running == 0
    # Once each: the platform ends a connection that answers a request twice.
    assert sorted(frame["id"] for frame in socket.frames) == ["next", "runs", "stop waits", "waits"]
    assert (chat._waiting_commands, chat._called_off) == ({}, set())


async def test_a_command_called_off_in_the_moment_it_came_is_answered(computer: Any) -> None:
    """Both frames can be there to read at once, so the second is served
    before the first's task has begun."""
    one = computer(max_concurrent_commands=1)
    chat, socket = one.chat()
    assert await one.line.acquire() is None  # another chat's command

    await chat._on_frame(socket, _command("c"))
    await chat._on_frame(socket, _call_off("c"))

    assert (await socket.answer_to("c"))["payload"]["details"] == {"reason": "called_off"}
    assert (await socket.answer_to("stop c"))["type"] == "ACK"
    assert (one.line.running, one.line.waiting) == (1, 0)


async def test_a_command_called_off_while_it_waits_for_a_slot_never_runs(computer: Any) -> None:
    one = computer(max_concurrent=1)
    chat, socket = one.chat()
    await one.slots.acquire()
    await chat._on_frame(socket, _command("c"))
    await _comes_true(lambda: one.line.running == 1)

    await chat._on_frame(socket, _call_off("c"))

    assert (await socket.answer_to("c"))["payload"]["details"] == {"reason": "called_off"}
    assert one.line.running == 0
    one.slots.release()
    assert not one.slots.locked()


async def test_a_command_called_off_while_its_folder_is_looked_at_never_runs(
    computer: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """On a share that is slow to answer that look takes as long as the share
    does, and the command has not started until it is over."""
    one = computer(max_concurrent=1)
    chat, socket = one.chat()
    ran, looking, answers = tmp_path / "ran", threading.Event(), threading.Event()
    look = handlers_module.assert_inside_jail

    def look_at_a_slow_share(*args: Any) -> Path:
        looking.set()
        answers.wait(PATIENCE)
        return look(*args)

    monkeypatch.setattr(handlers_module, "assert_inside_jail", look_at_a_slow_share)
    try:
        await chat._on_frame(socket, _command("c", f"open({str(ran)!r}, 'w')"))
        await _comes_true(looking.is_set)

        await chat._on_frame(socket, _call_off("c"))

        assert (await socket.answer_to("stop c"))["type"] == "ACK"
        await asyncio.sleep(0.05)
        # The thread can't be stopped, and holds its slot until it is done.
        assert one.slots.locked() and socket.to("c") == []
    finally:
        answers.set()

    assert (await socket.answer_to("c"))["payload"]["details"] == {"reason": "called_off"}
    assert (one.slots._taken, one.line.running) == (0, 0)
    assert not ran.exists()


async def test_a_command_that_comes_after_its_call_off_never_runs(
    computer: Any, tmp_path: Path
) -> None:
    """The platform sends the two from different tasks, so a stop that lands
    while the command is still being sent can overtake it."""
    one = computer()
    chat, socket = one.chat()
    ran = tmp_path / "ran"

    await chat._on_frame(socket, _call_off("late"))
    await chat._on_frame(socket, _command("late", f"open({str(ran)!r}, 'w')"))
    await chat._on_frame(socket, _command("another"))

    assert (await socket.answer_to("stop late"))["type"] == "ACK"
    assert (await socket.answer_to("late"))["payload"]["details"] == {"reason": "called_off"}
    assert (await socket.answer_to("another"))["type"] == "COMMAND_RESULT"
    assert not ran.exists()
    # Most call-offs find a command that has started or ended, and none of
    # those comes again: only so many are remembered.
    for n in range(200):
        await chat._on_frame(socket, _call_off(f"never was {n}"))
    assert len(chat._called_off_early) < 100


async def test_a_command_that_runs_is_not_called_off(computer: Any, tmp_path: Path) -> None:
    one = computer()
    go = tmp_path / "go"
    chat, socket = one.chat()
    await chat._on_frame(socket, _command("runs", _until(go) + "\nprint('done')"))
    await _comes_true(lambda: not chat._waiting_commands)

    await chat._on_frame(socket, _call_off("runs"))

    assert (await socket.answer_to("stop runs"))["type"] == "ACK"
    assert socket.to("runs") == []
    go.touch()
    answer = await socket.answer_to("runs")
    assert answer["type"] == "COMMAND_RESULT"
    assert answer["payload"]["stdout"].strip() == "done"


async def test_calling_off_what_is_not_there_is_only_acknowledged(computer: Any) -> None:
    one = computer()
    chat, socket = one.chat()
    await chat._on_frame(socket, _command("ended"))
    await socket.answer_to("ended")

    for request in ("ended", "never was"):
        await chat._on_frame(socket, _call_off(request))
        assert (await socket.answer_to(f"stop {request}"))["type"] == "ACK"

    assert [frame["id"] for frame in socket.frames] == ["ended", "stop ended", "stop never was"]


async def test_a_chat_calls_off_its_own_commands_and_no_others(computer: Any) -> None:
    one = computer(max_concurrent_commands=1)
    chat, socket = one.chat()
    other, other_socket = one.chat()
    assert await one.line.acquire() is None
    await chat._on_frame(socket, _command("c"))
    await _comes_true(lambda: one.line.waiting == 1)

    await other._on_frame(other_socket, _call_off("c"))

    assert (await other_socket.answer_to("stop c"))["type"] == "ACK"
    assert one.line.waiting == 1
    one.line.release()
    assert (await socket.answer_to("c"))["type"] == "COMMAND_RESULT"


async def test_a_session_that_ends_as_its_command_is_called_off_says_nothing_more(
    computer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both cancels reach the command's task at once: the session's end is the
    one that counts, and an answer would go out on a connection that is over."""
    one = computer(max_concurrent_commands=1)
    chat, socket = one.chat()
    assert await one.line.acquire() is None
    await chat._on_frame(socket, _command("c"))
    await _comes_true(lambda: one.line.waiting == 1)
    [task] = chat._dispatch_tasks
    send_frame = chat._send_frame

    async def send_as_the_session_ends(ws: Any, frame: Any) -> bool:
        if frame.id == "stop c":
            assert not task.done() and chat._called_off == {"c"}
            chat._cancel_dispatch_requests()
        return await send_frame(ws, frame)

    monkeypatch.setattr(chat, "_send_frame", send_as_the_session_ends)
    await chat._on_frame(socket, _call_off("c"))
    await asyncio.wait({task}, timeout=PATIENCE)

    assert task.cancelled()
    assert socket.to("c") == []
    assert (chat._waiting_commands, chat._called_off) == ({}, set())
    assert one.line.waiting == 0


async def test_a_waiting_command_counts_as_the_computer_being_used(computer: Any) -> None:
    """So that no update restarts it, and its chat isn't let go for idleness,
    with a command still to run."""
    one = computer(max_concurrent_commands=1)
    chat, socket = one.chat()
    assert await one.line.acquire() is None
    await chat._on_frame(socket, _command("c"))
    await _comes_true(lambda: one.line.waiting == 1)

    assert chat._has_work()
    assert not one.machine._quiet_for(0)

    one.line.release()
    await socket.answer_to("c")
    await _comes_true(lambda: not chat._has_work())
    assert one.machine._quiet_for(0)
