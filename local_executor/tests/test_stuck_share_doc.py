"""PROTOCOL.md says what a share that stops answering costs a running chat.

A control request's looks at a folder are bounded: five seconds, eight left
waiting. A file request on a chat's own connection is not. It runs in one of
the event loop's worker threads, and a thread that waits on a share that has
gone away holds its chat's slot, one of the machine's slots and the thread
until the share answers or the process is killed. Four of them hold every
machine slot, and other chats' file and shell requests are then refused.

Nothing here changes that. The tests hold the numbers PROTOCOL.md gives to
the code's, so that the two change together.

The numbers, not the sentences they are in: each is read out of the
statement that gives it, as digits or as a word, and compared as a number.
The checks used to look for whole phrases, so a sentence put another way
failed them with every number in it still right.

Each number by what it counts, all the same. Where a statement gives more
than one, each is read from the part of it that says what it is: two right
numbers given to each other's things are a wrong statement.
"""

from __future__ import annotations

import concurrent.futures
import os
import re
import sys
import threading
from pathlib import Path

import pytest

from autogpt_local_executor import daemon as daemon_module
from autogpt_local_executor import handlers, install
from autogpt_local_executor.audit import AuditWriter
from autogpt_local_executor.config import ShimConfig
from autogpt_local_executor.daemon import MachineSlots, ShimDaemon

ROOT = Path(__file__).resolve().parent.parent
# How long the platform waits for a request's reply: its side's number.
PLATFORM_REPLY_SECONDS = 30
# Not "one", which the text uses for "one of them" far more than for a count.
_WORDS = {
    word: number
    for number, word in enumerate(
        "two three four five six seven eight nine ten eleven twelve".split(), start=2
    )
}
# A number by itself: not part of a name, a version (3.13) or a decimal.
_NUMBER = re.compile(rf"(?<![\w.`])(\d+|{'|'.join(_WORDS)})(?![\w`]|\.\d)", re.IGNORECASE)


def _protocol() -> str:
    return (ROOT / "docs" / "PROTOCOL.md").read_text(encoding="utf-8")


def _section_as_written() -> str:
    protocol = _protocol()
    start = protocol.index("###### On a chat's own connection")
    return protocol[start : protocol.index("\n#### ", start)]


def _section() -> str:
    return " ".join(_section_as_written().split())


def _concurrency() -> str:
    protocol = _protocol()
    start = protocol.index("\n## Concurrency")
    return " ".join(protocol[start : protocol.index("\n## ", start + 1)].split())


def _numbers(text: str) -> list[int]:
    """The numbers `text` gives, in its order, written as digits or words."""
    return [
        int(found) if found.isdigit() else _WORDS[found.lower()] for found in _NUMBER.findall(text)
    ]


def _statement(text: str, *about: str) -> str:
    """The one sentence or list item of `text` that has each of `about`,
    wherever it stands and however the rest of it is put."""
    statements = re.split(r"(?<=[.;])\s+", text)
    found = [
        statement
        for statement in statements
        if all(words.lower() in statement.lower() for words in about)
    ]
    assert len(found) == 1, (about, found)
    return found[0]


def _part(statement: str, *about: str) -> str:
    """The one part of `statement`, between its commas and colons, that has
    each of `about`: what one of its numbers is said of."""
    found = [
        part
        for part in re.split(r"[,:]\s+", statement)
        if all(words.lower() in part.lower() for words in about)
    ]
    assert len(found) == 1, (about, found)
    return found[0]


def _the_number(pattern: str, text: str) -> int:
    """The number that stands where `pattern`'s group does in `text`."""
    found = re.search(pattern, text, re.IGNORECASE)
    assert found is not None, (pattern, text)
    (number,) = _numbers(found.group(1))
    return number


def _list_item(text: str, *about: str) -> str:
    """The one list item of `text`, as it is written, that has each of
    `about`: all its sentences, for a fact that takes more than one."""
    items = [" ".join(item.split()) for item in re.split(r"\n\s*\n|\n(?=- )", text)]
    found = [
        item
        for item in items
        if item.startswith("- ") and all(words.lower() in item.lower() for words in about)
    ]
    assert len(found) == 1, (about, found)
    return found[0]


def _worker_threads(cores: int, monkeypatch: pytest.MonkeyPatch) -> int:
    """How many worker threads the event loop's pool gets on a computer
    with `cores`, by this Python's own count."""
    with monkeypatch.context() as counted:
        counted.setattr(os, "cpu_count", lambda: cores)
        counted.setattr(os, "process_cpu_count", lambda: cores, raising=False)
        pool = concurrent.futures.ThreadPoolExecutor()
    try:
        return pool._max_workers
    finally:
        pool.shutdown()


def _where(thread: threading.Thread) -> tuple[str, bool]:
    return thread.name, thread.daemon


async def test_file_work_runs_in_the_event_loops_own_worker_threads() -> None:
    """Which is what a stuck request holds, and why the process can't exit
    while one is stuck: asyncio.run and the interpreter both wait for those
    threads, as they don't for a daemon thread."""
    read_in = await handlers._read_in_a_thread(lambda: _where(threading.current_thread()))
    changed_in = await handlers._run_to_completion(lambda: _where(threading.current_thread()))

    for name, is_daemon in (read_in, changed_in):
        assert name.startswith("asyncio_"), name
        assert not is_daemon


async def test_the_machine_has_as_many_slots_as_one_chat(tmp_path: Path) -> None:
    """So one chat's requests can hold them all."""
    config = ShimConfig(
        allowed_root=tmp_path / "workspace",
        audit_log_path=tmp_path / "audit.log",
        platform_url="http://localhost:9999",
        machine_id="test-machine",
    )
    machine = ShimDaemon(
        config,
        token_store=object(),
        audit=AuditWriter(path=config.audit_log_path, audit_key=b"a" * 32),
    )

    slots = machine._machine_work_semaphore
    assert isinstance(slots, MachineSlots)
    for _ in range(config.max_concurrent):
        assert not slots.locked()
        await slots.acquire()
    assert slots.locked()
    assert config.max_concurrent == 4


def test_the_section_gives_the_codes_numbers() -> None:
    section = _section()
    slots = ShimConfig.model_fields["max_concurrent"].default

    # A chat's slots and the machine's, each with its default.
    assert _numbers(_statement(section, "chat's request slots", "`max_concurrent`")) == [slots]
    assert _numbers(_statement(section, "machine's request slots")) == [slots]
    # By the limit the connection settled on, with the default as its example.
    assert "smaller" in _statement(section, "`HELLO_ACK.max_concurrent`", "shim's own setting")
    # As many stuck requests as the machine has slots hold them all.
    assert _numbers(_statement(section, "hold every one of them")) == [slots]
    assert _numbers(_statement(section, "for a slot", "`SHIM_OVERLOADED`")) == [
        int(daemon_module.MACHINE_WORK_WAIT_SECONDS)
    ]
    # Two waits in one statement: the platform's for the reply, and the
    # session's end for its requests.
    let_go = _statement(section, "let go")
    assert _numbers(_part(let_go, "platform waits")) == [PLATFORM_REPLY_SECONDS]
    assert _numbers(_part(let_go, "let go")) == [int(daemon_module.DISPATCH_DRAIN_SECONDS)]


def test_the_section_gives_pythons_numbers_for_the_worker_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The event loop's pool: so many more threads than the cores Python
    counts, up to a most, with examples. The rule's two numbers are this
    Python's own, and each example is what this Python gives a computer of
    that size, in whichever order the text gives them."""
    threads_item = _list_item(_section_as_written(), "event loop's worker threads")
    slots = ShimConfig.model_fields["max_concurrent"].default
    more = _worker_threads(1, monkeypatch) - 1
    most = _worker_threads(10_000, monkeypatch)
    assert (more, most) == (4, 32)

    given = _numbers(threads_item)
    for of_the_rule in (more, most):
        assert of_the_rule in given, (of_the_rule, threads_item)
        given.remove(of_the_rule)
    examples = list(zip(given[::2], given[1::2], strict=True))
    assert examples, threads_item
    for example in examples:
        # More threads than cores, whichever of the two comes first.
        cores, threads = sorted(example)
        assert threads == _worker_threads(cores, monkeypatch), (example, threads_item)

    # From which Python on the cores are the ones the process may use.
    version = re.search(r"Python (\d+)\.(\d+)", threads_item)
    assert version is not None and "process may use" in threads_item
    since = (int(version.group(1)), int(version.group(2)))
    assert hasattr(os, "process_cpu_count") is (sys.version_info[:2] >= since)

    # What the held threads leave of a small computer's: the slots, the
    # computer's cores, how many of its threads are left, and how many it
    # has. Each by where it stands: the count that goes with "-core" is the
    # cores, and the one after "leave" is what is left.
    leave = _statement(_section(), "held threads leave")
    assert _numbers(_part(leave, "default")) == [slots]
    of_a_computer = _part(leave, "held threads leave")
    small = _the_number(r"(\S+)-core", of_a_computer)
    left = _the_number(r"\bleave (\S+)", of_a_computer)
    it_has = _numbers(of_a_computer)
    for told_apart in (small, left):
        it_has.remove(told_apart)
    assert it_has == [_worker_threads(small, monkeypatch)], of_a_computer
    assert left == it_has[0] - slots, of_a_computer


def test_the_section_says_what_is_refused_and_what_still_works() -> None:
    section = _section()

    assert '`SHIM_OVERLOADED` with `details.reason: "machine_busy"`' in section
    assert "`SHIM_OVERLOADED` (`details.max_concurrent`)" in section
    assert "the control connection" in section and "`COMPUTER_TOOL_CALL`s" in section
    # The platform's wait for the reply frees none of what is held.
    waited = _part(_statement(section, "waits for the reply"), "waits for the reply")
    assert _numbers(waited) == [PLATFORM_REPLY_SECONDS] and "free none" in waited


def test_the_section_says_what_the_person_does() -> None:
    section = _section()

    assert "restart the shim" in section
    assert f"`launchctl kickstart -k gui/$(id -u)/{install.LAUNCHD_LABEL}`" in section
    unit = install.SYSTEMD_UNIT_NAME.removesuffix(".service")
    assert f"`systemctl --user restart {unit}`" in section
    task = install.TASKSCHED_TASK_NAME
    assert f"`schtasks /End /TN {task}`" in section and f"`schtasks /Run /TN {task}`" in section
    assert "has to be killed" in section


def test_the_bounded_looks_no_longer_read_as_covering_a_chats_requests() -> None:
    protocol = " ".join((ROOT / "docs" / "PROTOCOL.md").read_text(encoding="utf-8").split())

    assert "Activations and restores of other chats, whose folders are other folders" in protocol
    # The folder picker's own calls take turns, which the section says too.
    assert "The folder picker takes one call at a time" in protocol
    assert re.search(r"A chat's own file requests are another matter", protocol)


def test_the_concurrency_section_gives_the_same_numbers_and_points_here() -> None:
    """Wherever in the section its sentences stand: the check used to read
    its first 1500 characters, so text added above the sentence failed it."""
    concurrency = _concurrency()
    slots = ShimConfig.model_fields["max_concurrent"].default

    assert _numbers(_statement(concurrency, "`HELLO_ACK.max_concurrent`", "default")) == [slots]
    assert _numbers(_statement(concurrency, "waits up to", "`SHIM_OVERLOADED`")) == [
        int(daemon_module.MACHINE_WORK_WAIT_SECONDS)
    ]
    # It points at the section above from where the slots are described.
    pointer = _statement(concurrency, "(#on-a-chats-own-connection)")
    assert _numbers(pointer) == [slots]
    assert "stopped answering" in pointer
