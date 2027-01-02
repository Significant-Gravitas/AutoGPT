"""What the daemon says of itself on this computer, and what another
program here may ask of it: to pause, to stop, and to stop if nothing is
using this computer.

The platform learns the daemon's state over the connection (STATUS). A
program on the same computer had no way to: `autogpt-shim status` printed
the configuration, and nothing could show whether the computer was
connected, or that a chat was using it. `status` reads it here, and so
does the tray program (tray/), which shows the connection on the desktop.

It is a small file, `status.json`, which the daemon replaces in one step
when something changes and every HEARTBEAT_SECONDS besides. A file and not
a socket: nothing listens, so there is nothing to connect to or to keep
other accounts out of beyond the file's own mode; a reader needs no
protocol; and the daemon's last word outlasts it, which is how a reader
learns why it stopped. `_payload` is all the file holds: nothing of the
sign-in, no folder, nothing of a chat.

A reader tells a live state from a stale one (read). A daemon's last word
is `stopped`. A state of any other phase counts only while it is younger
than STALE_SECONDS and the process that wrote it still runs: a daemon that
died without a last word, or hangs, stops writing, and the reader says
that it isn't running, whatever phase the file names.

The files are in a folder of the deployment's own inside the shim's own
folder (folder). The platform keeps one connection for each computer, and
the daemon holds a lock there for as long as it runs (DaemonState.open):
a second daemon for the same deployment is told the first one's process
and doesn't start. Without the lock both connected in turn, and the
platform ended the earlier one each time.

Pause is a file as well (`paused`), so it outlasts the daemon and the
program that asked. A paused daemon keeps running with no connection and
no chats, and looks at the file every TICK_SECONDS: taking the file away
connects it again, whatever started it (a terminal, a service manager,
the tray program), and none of them has to know how to start a daemon
that had exited.
`stop` names the process that is asked to end, for Windows, which has no
signal a daemon could end cleanly on.

`stop-if-idle` asks the same of a daemon only while nothing is using this
computer, which is for the daemon alone to say: the file above is written
a moment after the fact, and a program that read "idle" there and then
stopped the daemon cut off a request that had begun in between. So the
daemon decides, on its own loop, from what it knows that moment, and from
that same moment takes no further request (daemon.ShimDaemon._stop_if_idle).

Either answer is in so many words, and names the ask (IdleStop.id). A no
is the file `not-idle`, and the daemon goes on. A yes is the daemon's last
word: it stopped for the reason IDLE, and `answered` is the ask. A daemon
that ended for anything else has not said that nothing is using the
computer, however cleanly it ended.

Such an ask is for one run of one daemon and for no other. It names the
process and, since Windows gives a process's number out again, the value
that daemon made up when it started and says in its state (`run`): no
later process has it. A daemon that starts takes away any ask it finds,
which can't be for it. And the asker takes its ask back when it stops
waiting, whatever it was told (withdraw_stop_if_idle).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import hashlib
import json
import logging
import os
import secrets
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO, Any, TypeVar

from .audit import _fallback_path
from .auth import CredentialScope, _lock_without_waiting, _unlock
from .config import ShimConfig, _canonical_endpoint
from .fsops import temporary_sibling

logger = logging.getLogger(__name__)

_Answer = TypeVar("_Answer")

STATE_VERSION = 1
# How often the daemon looks for a pause or a stop, and writes a change.
TICK_SECONDS = 1.0
# How many more times a daemon that is starting looks for its pause when a
# look couldn't tell, before it goes by "not paused" and connects.
FIRST_LOOKS = 5
# How often it writes with nothing changed, and how old a reader lets the
# file be: three writes missed.
HEARTBEAT_SECONDS = 3.0
STALE_SECONDS = 10.0
# How often a file is put in place before the write is given up (write_file).
REPLACE_TRIES = 5
# How long the daemon's last word waits for a write that is under way,
# and then for its own.
CLOSE_WAIT_SECONDS = 2.0
# How long a look for the pause and the stop waits for the write its own
# tick started, before it looks without it.
WRITE_WAIT_SECONDS = 1.0
# How long a stop asked for "if nothing is using this computer" stands:
# its asker waits no longer for the daemon's answer, and a daemon that came
# to it later would stop for an ask nobody takes up.
ANSWER_SECONDS = 10.0
# How long after a chat's last request the computer still counts as in
# use. A chat's work is many short requests, and a sign that went out
# between two of them would flicker.
IN_USE_SECONDS = 10.0

STARTING = "starting"
CONNECTING = "connecting"
CONNECTED = "connected"
PAUSED = "paused"
STOPPED = "stopped"
# Why a daemon stopped that was asked to if nothing is using this computer,
# and found that nothing was: its yes to that ask (DaemonState.accept).
IDLE = "idle"

# For macOS, which asks a person before a program may see the screen or
# control it: which of the two it has not allowed, and what to do.
_NOT_ALLOWED = (
    "Computer use is not working: macOS has not allowed it. In System Settings, under "
    "Privacy & Security, allow {}, then start AutoGPT again."
)

# Why a daemon that is starting or connecting has not gone on: it asked the
# keychain for something, and the keychain has not answered. A keychain
# answers at once or asks a person first: macOS asks on the screen whether
# this program may use an item that another build of it wrote, and waits
# for as long as that takes.
KEYCHAIN = "keychain"
# How long a read of the keychain may take before the daemon says that it
# is what it waits for: longer than a keychain that answers by itself.
KEYCHAIN_SAID_AFTER_SECONDS = 2.0

# Why the daemon isn't connected, by the word the file carries, in a
# sentence a person reads, whatever shows it to them: none of them names a
# part of the program.
WHY: dict[str, str] = {
    KEYCHAIN: (
        "Waiting for the keychain, which may be asking on this computer's screen whether "
        "AutoGPT may use it. AutoGPT connects once that is answered."
    ),
    "retrying": "Can't reach AutoGPT right now. Trying again.",
    "waiting": "Waiting for this computer to be ready. Trying again.",
    "signed_out": "Not signed in.",
    "refused": "AutoGPT didn't accept this computer's sign-in. Sign in again; the logs say why.",
    "setting": "A setting or a missing part keeps AutoGPT from starting. The logs say which.",
    "replaced": "Another copy of AutoGPT connected as this computer.",
    "revoked": "AutoGPT ended this computer's connection. Sign in again to reconnect.",
    "outdated": "This version doesn't match AutoGPT's. Install the newest one.",
    "ended": "AutoGPT closed the connection. The logs say why.",
    "stopped": "Stopped.",
    IDLE: "Stopped when asked to, while this computer was not in use.",
    "crashed": "Stopped unexpectedly. The logs say why.",
}
NOT_RUNNING = "Not running."
# Why computer use is not working on a computer that has it turned on, by
# the word the file carries, in a sentence a person reads. The computer is
# connected all the same, for files and for commands: the daemon goes on
# without what can't work (daemon.ShimDaemon._computer_use_works), and
# its log has the rest.
NO_COMPUTER_USE: dict[str, str] = {
    "missing": (
        "Computer use is not working: a part it needs is missing from this computer. "
        "The logs say how to add it."
    ),
    "not_starting": (
        "Computer use is not working: a part it needs did not start. The logs say why."
    ),
    "no_desktop": (
        "Computer use is not working: AutoGPT found no desktop to control on this computer."
    ),
    "accessibility": _NOT_ALLOWED.format("Accessibility"),
    "screen_recording": _NOT_ALLOWED.format("Screen Recording"),
    "accessibility+screen_recording": _NOT_ALLOWED.format("Accessibility and Screen Recording"),
}
# The reasons a daemon stops for that leave this computer no sign-in to
# connect with: none kept, one AutoGPT didn't take, one AutoGPT took away.
NO_SIGN_IN = frozenset({"signed_out", "refused", "revoked"})


def own_folder() -> Path:
    """The shim's own folder, which every shim of the account uses whatever
    its config file: AUTOGPT_SHIM_FALLBACK_DIR, by default
    ~/.autogpt-local-executor."""
    return _fallback_path().parent


def name_of_a_start(config: ShimConfig, arguments: Sequence[str]) -> str:
    """A name for one start of the daemon: every setting it was given
    (the AutoGPT it connects to and signs in at among them), the arguments
    it is started with, and the program's version.

    The daemon says it of its own start (DaemonState.started_as). `connect`
    makes it for the start it would have the service manager make, and
    takes what runs for that start only where the daemon says the same: a
    daemon that connects to another AutoGPT, or runs with another setting
    (a config file that was changed under it: the name this computer has
    in AutoGPT, say), one started from an entry that has changed since,
    and one of an earlier version each say another name. The entry's file
    can't tell: it says what would be started, not what was.

    The settings are the ones `config` was given, by its file, its
    environment and its options, and not the ones it left at their
    defaults: a default is worked out by each process for itself (the
    folder a start is made in is part of one), and the daemon and
    `connect` are two. For the same reason this is asked before a start
    gives itself a setting (the computer's ID, daemon.resolve_machine_id).
    What a setting comes to where it is left alone is the version's own,
    and the version is part of the name.

    A name and not the things themselves: the arguments can hold a folder,
    and the state file holds none."""
    from . import packaged
    from ._version import __version__

    start = [
        config.model_dump(mode="json", exclude_unset=True),
        list(arguments),
        packaged.version_line(__version__),
    ]
    told = json.dumps(start, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(told.encode()).hexdigest()[:16]


def name_of_a_sign_in(config: ShimConfig) -> str:
    """A name for the sign-in a daemon with these settings uses: the
    AutoGPT it connects to and the pages it signs in at, which is what a
    stored sign-in is kept under (auth.CredentialScope).

    A daemon's state is kept for each address it connects to (folder), and
    one address can be signed in to through more than one set of pages. So
    "connected", read from that folder, is not yet "with the sign-in this
    run would use": `connect` takes it for that only where the daemon says
    this name."""
    told = json.dumps(asdict(CredentialScope.from_config(config)), sort_keys=True)
    return hashlib.sha256(told.encode()).hexdigest()[:16]


def folder(config: ShimConfig) -> Path:
    """Where the state of the daemon for `config`'s deployment is kept:
    `state/<a name made from the address it connects to>` in the shim's own
    folder (AUTOGPT_SHIM_FALLBACK_DIR, by default ~/.autogpt-local-executor),
    whatever config file and audit log the daemon was started with."""
    address = _canonical_endpoint(config.derived_ws_url.rstrip("/"))
    name = hashlib.sha256(address.encode()).hexdigest()[:16]
    return own_folder() / "state" / name


@dataclass(frozen=True)
class State:
    """What the daemon last wrote, and whether it still stands (`live`)."""

    phase: str
    since: float
    why: str | None
    signed_in: bool | None
    # Whether computer use is turned on for this run of the daemon.
    # Turned on is not the same as working: `computer_use_problem` says
    # where it is on and can't work.
    computer_use: bool
    busy: bool
    last_work_at: float | None
    pid: int
    written_at: float
    live: bool
    # What the daemon made up for this run of it, which names it together
    # with `pid`; None in a state from before there was one.
    run: str | None = None
    # What the daemon says it was started as (name_of_a_start): the AutoGPT
    # it connects to and signs in at, the arguments it was started with and
    # its version, as one name. None in a state from before there was one.
    started_as: str | None = None
    # The sign-in it uses (name_of_a_sign_in): the AutoGPT it connects to
    # and the pages it signs in at, as one name. None in a state from
    # before there was one.
    signs_in_as: str | None = None
    # In a last word whose reason is IDLE: the ask the daemon stopped for
    # (IdleStop.id).
    answered: str | None = None
    # Whether commands are turned on for this run of the daemon. On in a
    # state that doesn't say: a daemon of an earlier version said nothing
    # of commands, and ran them where it was started with them. Taken for
    # off, the menu showed Commands unticked for a connection that ran
    # them. What may run is never shown as off.
    commands: bool = True
    # Why computer use, which is turned on, is not working (a word of
    # NO_COMPUTER_USE), or None.
    computer_use_problem: str | None = None
    # The commands this computer is running and holding back (work_limits),
    # the processor's load when the owner set a limit on it, and that limit.
    # Zero and None in a state from before there were any.
    commands_running: int = 0
    commands_waiting: int = 0
    cpu_percent: int | None = None
    max_cpu_percent: int | None = None

    @property
    def connected(self) -> bool:
        return self.live and self.phase == CONNECTED

    def in_use(self, now: float) -> bool:
        """Whether a chat is using this computer: a request of one is being
        handled, or one was within IN_USE_SECONDS."""
        if not self.connected:
            return False
        recent = self.last_work_at is not None and 0 <= now - self.last_work_at < IN_USE_SECONDS
        return self.busy or recent


def describe(state: State | None, now: float | None = None) -> str:
    """The daemon's state in a sentence a person reads."""
    now = time.time() if now is None else now
    if state is None or (not state.live and state.phase != STOPPED):
        return NOT_RUNNING
    if state.phase == STOPPED:
        return WHY.get(state.why or "", WHY["ended"])
    if state.phase == PAUSED:
        return "Paused."
    if state.phase == CONNECTED:
        if state.in_use(now):
            return "A chat is using this computer."
        try:
            return f"Connected since {time.strftime('%H:%M', time.localtime(state.since))}."
        except (OverflowError, OSError, ValueError):
            # A time no clock gives, in a file something else wrote.
            return "Connected."
    if state.why == KEYCHAIN:
        return WHY[KEYCHAIN]
    if state.phase == CONNECTING and state.why:
        return WHY.get(state.why, WHY["retrying"])
    return "Connecting." if state.phase == CONNECTING else "Starting."


def on_or_off(state: State) -> list[str]:
    """Whether computer use and commands are on for the daemon that wrote
    `state`, a line each, for `autogpt-shim status`. Computer use that is
    on and not working is said as that, with what to do."""
    computer_use = f"Computer use: {'on' if state.computer_use else 'off'}"
    if state.computer_use and state.computer_use_problem is not None:
        computer_use = NO_COMPUTER_USE.get(
            state.computer_use_problem, NO_COMPUTER_USE["not_starting"]
        )
    return [computer_use, f"Commands: {'on' if state.commands else 'off'}"]


def work_lines(state: State) -> list[str]:
    """What this computer is running and holding back, for `autogpt-shim
    status`: nothing where there is neither work nor a limit to speak of."""
    lines: list[str] = []
    if state.commands_running or state.commands_waiting:
        lines.append(
            f"Commands: {state.commands_running} running, {state.commands_waiting} waiting"
        )
    if state.max_cpu_percent is not None:
        load = "unknown" if state.cpu_percent is None else f"{state.cpu_percent}%"
        lines.append(f"Processor: {load}, new commands wait above {state.max_cpu_percent}%")
    return lines


def _a_count(held: object) -> int:
    return held if isinstance(held, int) and not isinstance(held, bool) and held >= 0 else 0


def _a_percent(held: object) -> int | None:
    if isinstance(held, int) and not isinstance(held, bool) and 0 <= held <= 100:
        return held
    return None


def read(
    where: Path,
    *,
    clock: Callable[[], float] = time.time,
    runs: Callable[[int], bool] | None = None,
) -> State | None:
    """The state in `where`, or None when there is none that can be read.

    `live` says whether to believe it: written within STALE_SECONDS (by this
    computer's clock either way, so a clock set back doesn't make an old
    file young) by a process that still runs. A daemon's last word
    (`stopped`) is never live, and is still what happened."""
    try:
        held = json.loads((where / "status.json").read_bytes())
        if held.get("v") != STATE_VERSION:
            return None
        pid, written_at = int(held["pid"]), float(held["written_at"])
        last = held.get("last_work_at")
        fresh = abs(clock() - written_at) <= STALE_SECONDS
        return State(
            phase=str(held["phase"]),
            since=float(held["since"]),
            why=None if held.get("why") is None else str(held["why"]),
            signed_in=held.get("signed_in") if isinstance(held.get("signed_in"), bool) else None,
            computer_use=held.get("computer_use") is True,
            busy=held.get("busy") is True,
            last_work_at=None if last is None else float(last),
            pid=pid,
            written_at=written_at,
            live=held["phase"] != STOPPED and fresh and (runs or process_runs)(pid),
            run=_a_name(held.get("run")),
            started_as=_a_name(held.get("started_as")),
            signs_in_as=_a_name(held.get("signs_in_as")),
            answered=_a_name(held.get("answered")),
            commands=held.get("commands") is not False,
            computer_use_problem=_a_name(held.get("computer_use_problem")),
            commands_running=_a_count(held.get("commands_running")),
            commands_waiting=_a_count(held.get("commands_waiting")),
            cpu_percent=_a_percent(held.get("cpu_percent")),
            max_cpu_percent=_a_percent(held.get("max_cpu_percent")),
        )
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        # None yet, one being replaced this moment (Windows), or not a state
        # (a number no process ID or time can be, say).
        return None


def _a_name(held: object) -> str | None:
    """A name a daemon or an asker made up, as a file holds it, or None
    for anything else."""
    return held if isinstance(held, str) and held else None


def _in_a_thread_of_its_own(work: Callable[[], _Answer]) -> concurrent.futures.Future[_Answer]:
    """Do `work` in a thread of its own that the program's end doesn't wait
    for, and give what it answers.

    Not `asyncio.to_thread`: its threads are the event loop's own, which
    `asyncio.run` waits for before it returns (for good on Python 3.11, for
    five minutes on 3.12), and the interpreter again as it exits. A write
    to a home folder that stalls would hold a daemon that was told to stop
    for as long as the stall lasted."""
    answer: concurrent.futures.Future[_Answer] = concurrent.futures.Future()

    def run() -> None:
        # Marked as running before the work: a caller that is cancelled
        # meanwhile (the daemon's stop) passes its cancel on to this answer,
        # which then can't be given, and giving it anyway raised in this
        # thread at every such stop. A running answer isn't cancelled; one
        # cancelled before the thread got here has no work to do.
        if not answer.set_running_or_notify_cancel():
            return
        try:
            said = work()
        except BaseException as exc:
            answer.set_exception(exc)
        else:
            answer.set_result(said)

    threading.Thread(target=run, name="autogpt-shim-state", daemon=True).start()
    return answer


_kernel32: Any = None


def _process_calls() -> Any:
    """kernel32, with the calls process_runs makes of it set up. Once: the
    tray program asks about its daemon every second."""
    global _kernel32
    if sys.platform == "win32" and _kernel32 is None:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, wintypes.LPDWORD]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        _kernel32 = kernel32
    return _kernel32


def process_runs(pid: int) -> bool:
    """Whether process `pid` exists. True when that can't be told: the
    file's age is then what a reader goes by."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        # Not os.kill: on Windows that ends the process it is given.
        import ctypes
        from ctypes import wintypes

        kernel32 = _process_calls()
        query_limited, still_active, access_denied = 0x1000, 259, 5
        handle = kernel32.OpenProcess(query_limited, False, pid)
        if not handle:
            return ctypes.get_last_error() == access_denied
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == still_active
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def pause_set(where: Path) -> bool | None:
    """Whether a pause is set in `where`, or None where that can't be told:
    a folder that for the moment can't be looked in (a network home that
    stalls) says nothing either way."""
    try:
        (where / "paused").stat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return None
    return True


def is_paused(where: Path) -> bool:
    """For a reader: a pause that is known to be set."""
    return pause_set(where) is True


def pause(where: Path) -> None:
    """Pause the daemon for this folder's deployment, now and at every
    start, until `resume`."""
    write_file(where / "paused", b"")


def resume(where: Path) -> None:
    (where / "paused").unlink(missing_ok=True)


def ask_to_stop(where: Path, pid: int) -> None:
    """Ask the daemon that is process `pid` to stop as it does for its
    service manager's signal. Another process doesn't take it for itself."""
    write_file(where / "stop", str(pid).encode("ascii"))


def stop_asked(where: Path, pid: int) -> bool:
    """Whether a stop is asked of process `pid`, which takes it by this."""
    try:
        asked = int((where / "stop").read_bytes()) == pid
        if asked:
            (where / "stop").unlink(missing_ok=True)
        return asked
    except (OSError, ValueError):
        return False


@dataclass(frozen=True)
class IdleStop:
    """A stop asked of a daemon for as long as nothing is using this
    computer."""

    # How long no request may have been under way, in seconds.
    quiet: float
    # The time of day until which the ask stands (ANSWER_SECONDS).
    by: float
    # The ask's own name, which its asker made up: the daemon's answer
    # names it, a no (declined) and a yes (State.answered) alike, so that
    # no answer is taken for the answer to another ask.
    id: str


def ask_to_stop_if_idle(
    where: Path, pid: int, run: str, quiet: float, *, clock: Callable[[], float] = time.time
) -> IdleStop:
    """Ask the daemon that is process `pid`, in the run of it that calls
    itself `run` (State.run), to stop, as `ask_to_stop` does, if no request
    has been under way on this computer for `quiet` seconds. The daemon
    decides: it stops, and says in its last word that it stopped for this
    ask, or it declines (`declined`) and goes on. An ask the daemon hasn't
    come to within ANSWER_SECONDS no longer stands.

    By both, and not by the process alone: Windows gives a process's
    number out again, and an ask left in the folder would otherwise be
    taken by a later daemon that happened to get the same one. The asker
    takes its ask back when it stops waiting (withdraw_stop_if_idle)."""
    ask = IdleStop(quiet=float(quiet), by=clock() + ANSWER_SECONDS, id=secrets.token_hex(8))
    with contextlib.suppress(OSError):
        # The answer to an ask before this one.
        (where / "not-idle").unlink(missing_ok=True)
    asked = {"pid": pid, "run": run, "quiet": ask.quiet, "by": ask.by, "id": ask.id}
    write_file(where / "stop-if-idle", json.dumps(asked).encode("ascii"))
    return ask


def stop_if_idle_asked(where: Path, pid: int, run: str) -> IdleStop | None:
    """The stop that is asked of process `pid`, in its run `run`, if
    nothing is using this computer, which takes it by this, or None. An
    ask that names another process, or another run of this one, is not
    taken. Whether it still stands is for the daemon to say when it
    decides (DaemonState.stands)."""
    try:
        held = json.loads((where / "stop-if-idle").read_bytes())
        if int(held["pid"]) != pid or held["run"] != run:
            return None
        (where / "stop-if-idle").unlink(missing_ok=True)
        ask = IdleStop(quiet=float(held["quiet"]), by=float(held["by"]), id=held["id"])
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return None
    # Not a time that can be waited for (a number no clock gives, in a file
    # something else wrote), or no name to answer by: no ask.
    return ask if ask.quiet >= 0 and _a_name(ask.id) is not None else None


def withdraw_stop_if_idle(where: Path, ask: IdleStop) -> bool:
    """Take `ask` back, if the daemon didn't come to it: whether it was
    still there. Another ask that is there in its place (a later one, or
    another program's) is not this asker's to take away."""
    for _refused in range(REPLACE_TRIES):
        try:
            if json.loads((where / "stop-if-idle").read_bytes())["id"] != ask.id:
                return False
            (where / "stop-if-idle").unlink()
        except PermissionError:
            # Windows won't open or delete a file another process has open,
            # which the daemon has for the instant its look takes.
            time.sleep(0.02)
        except (OSError, ValueError, TypeError, KeyError):
            return False
        else:
            return True
    return False


def declined(where: Path, ask: IdleStop) -> bool:
    """Whether the daemon answered `ask` with no: something is using this
    computer."""
    try:
        return (where / "not-idle").read_bytes().decode("ascii") == ask.id
    except (OSError, ValueError):
        return False


def stopped_for(where: Path, pid: int) -> str | None:
    """The ask that the daemon that was process `pid` stopped for, by its
    last word (IdleStop.id), or None: it has not stopped, it stopped for
    another reason, or its last word could not be written or read. Only
    this is a daemon's yes."""
    last = read(where)
    if last is None or last.pid != pid or (last.phase, last.why) != (STOPPED, IDLE):
        return None
    return last.answered


def _forget_asks_of_earlier_daemons(where: Path) -> None:
    """Take away a stop-if-idle that is in the folder as a daemon starts,
    and an earlier daemon's no. None can be for this daemon: an ask names
    the run it is for, and this one's name is not made up yet, let alone
    said. One left by a program that went away while it waited was for an
    earlier process, which may have had this one's number."""
    for name in ("not-idle", "stop-if-idle"):
        with contextlib.suppress(OSError):
            (where / name).unlink(missing_ok=True)


def take_lock(path: Path) -> tuple[IO[bytes] | None, bool]:
    """Take the lock file at `path` without waiting, and say whether it was
    free. The handle holds the lock until it is closed; there is none when
    another process holds it, or when the folder takes no locks (some
    network homes), which counts as free: the program then runs as it did
    before there was a lock."""
    _make_private(path.parent)
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
    handle = os.fdopen(os.open(path, flags, 0o600), "r+b")
    try:
        if _lock_without_waiting(handle):
            return handle, True
    except OSError as exc:
        logger.warning("Could not lock %s (%s); not checking for a second copy", path, exc)
        handle.close()
        return None, True
    handle.close()
    return None, False


def write_file(path: Path, data: bytes) -> None:
    """Put `data` at `path` in one step, in a file only its owner reads, in
    a folder only its owner opens."""
    _make_private(path.parent)
    temp = temporary_sibling(path)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    try:
        with os.fdopen(os.open(temp, flags, 0o600), "wb") as file:
            file.write(data)
        for _refused in range(REPLACE_TRIES - 1):
            try:
                os.replace(temp, path)
                return
            except PermissionError:
                # Windows won't replace a file another process has open,
                # which a reader here has for the instant a read takes.
                time.sleep(0.02)
        os.replace(temp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp)
        raise


def _make_private(folder: Path) -> None:
    """Make `folder`, and each folder above it that isn't there yet, for
    the account alone (`_make_for_the_account`). `mkdir(parents=True)`
    gives its mode to the last one only and the account's default to those
    above it: under a loose umask another account could write in one of
    them, and rename the daemon's folder, with its lock and its pause, out
    from under it."""
    missing: list[Path] = []
    at = folder
    while not at.exists():
        missing.append(at)
        if at.parent == at:
            break
        at = at.parent
    for one in reversed(missing):
        _make_for_the_account(one)


def _make_for_the_account(folder: Path) -> None:
    """Make one folder for the account alone.

    On Windows that is not `mkdir`'s mode, which gives a folder to its
    owner alone: of what a program makes that was started as an
    administrator, Windows calls the administrators' group the owner, and
    the same account, started as any program is, has no way into such a
    folder (windows_private). Where Windows won't make the folder for the
    account by name, it is made by its mode, and the log says what that
    can come to. Nothing leans on that way for who may open the folder: a
    Python before 3.12.4 ignores the mode on Windows, and the folder then
    has the entries of the folder above it."""
    refused: OSError | None = None
    if sys.platform == "win32":
        from . import windows_private

        try:
            windows_private.make(folder)
            return
        except FileExistsError:
            # A file is where the folder would be. That is no refusal to
            # make it by name, and it is said as it is.
            raise
        except OSError as exc:
            refused = exc
    folder.mkdir(mode=0o700, exist_ok=True)
    if refused is not None:
        # Said once the folder is there: where it could not be made either
        # way (no folder above it, say), that error is the one to read.
        logger.warning(
            "Windows would not make %s for this account by name (%s), so it is made by "
            "its mode: for its owner alone, where this Python gives the mode an effect on "
            "Windows (3.12.4 and later). If this start was made as an administrator, a later "
            "start without an administrator's rights may not be able to open the folder.",
            folder,
            refused,
        )


class AlreadyRunning(Exception):
    """A daemon for this deployment runs already. `pid` is its process,
    when its state says."""

    def __init__(self, pid: int | None) -> None:
        super().__init__(pid)
        self.pid = pid


@dataclass(frozen=True)
class Asked:
    """What the daemon found asked of it at a tick."""

    paused: bool
    stop: bool
    # A stop that is asked for only if nothing is using this computer.
    if_idle: IdleStop | None = None


class DaemonState:
    """The running daemon's side: it holds the deployment's lock, keeps the
    state, and writes it when it changed or a heartbeat is due (tick).

    Everything but the file work runs on the daemon's event loop. A hung
    loop therefore stops the writes, which is what a reader notices."""

    def __init__(
        self,
        where: Path,
        *,
        computer_use: bool = True,
        commands: bool = True,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
        lock: IO[bytes] | None = None,
    ) -> None:
        self.where = where
        # The time of day, which the file says, and a clock that only goes
        # forward, which the heartbeat goes by: set back an hour, the time
        # of day would hold the next heartbeat off for that hour, and a
        # reader would take the daemon for one that had stopped.
        self._clock = clock
        self._monotonic = monotonic
        self._lock = lock
        self._pid = os.getpid()
        # This run of the daemon, by a name no other has: what is asked of
        # it alone names it by this and its process (ask_to_stop_if_idle).
        self.run = secrets.token_hex(8)
        # The ask this daemon said yes to, if it did (accept).
        self._accepted: IdleStop | None = None
        # Whether the daemon's stop was its yes to an ask (close): what
        # `start` then ends with says so too (supervise.IDLE_STOP).
        self.said_yes = False
        self._fields: dict[str, Any] = {
            "phase": STARTING,
            "since": clock(),
            "why": None,
            "signed_in": None,
            "computer_use": computer_use,
            "commands": commands,
            "computer_use_problem": None,
            "last_work_at": None,
            "commands_running": 0,
            "commands_waiting": 0,
            "cpu_percent": None,
            "max_cpu_percent": None,
        }
        self._working = 0
        self._changed = True
        # The reason the state gave before it gave the keychain as one
        # (waits_for_the_keychain), to give again once the keychain answered.
        self._why_before_the_keychain: str | None = None
        self._written_at = 0.0
        # The pause as last seen. A look that fails leaves it as it was: a
        # paused daemon that took "can't tell" for "not paused" connected
        # again on one bad read of its folder.
        self._paused = False
        # Whether any look has told yet. Until one has, "not paused" is a
        # guess: the daemon looks a few more times before its first connect.
        self.pause_known = False
        # One write at a time, and none after the last word: a heartbeat's
        # write runs in a thread, which the daemon's stop doesn't wait for.
        self._writing = threading.Lock()
        self._closed = False
        # The heartbeat's write that was started last. While it hasn't
        # ended, no other is started.
        self._write_under_way: concurrent.futures.Future[None] | None = None

    @classmethod
    def open(cls, config: ShimConfig) -> DaemonState:
        """Take the lock of `config`'s deployment and say `starting`.
        AlreadyRunning when another daemon holds the lock."""
        where = folder(config)
        try:
            lock, free = take_lock(where / "lock")
        except OSError as exc:
            # A home folder the state can't be kept in doesn't keep the
            # computer from connecting: nothing is said of it here, is all.
            logger.warning("The daemon's state can't be kept in %s: %s", where, exc)
            lock, free = None, True
        if not free:
            running = read(where)
            raise AlreadyRunning(running.pid if running is not None and running.live else None)
        with contextlib.suppress(OSError):
            # A stop that was asked of a daemon before this one.
            (where / "stop").unlink(missing_ok=True)
        _forget_asks_of_earlier_daemons(where)
        state = cls(
            where,
            computer_use=config.enable_computer_use,
            commands=config.enable_shell,
            lock=lock,
        )
        state._put(state._payload())
        return state

    def started_as(self, name: str, signs_in_as: str | None = None) -> None:
        """Say what this daemon was started as (name_of_a_start) and which
        sign-in it uses (name_of_a_sign_in), in every word it writes from
        here on, its last one included."""
        self._fields["started_as"] = name
        if signs_in_as is not None:
            self._fields["signs_in_as"] = signs_in_as
        self._put(self._payload())

    def set(
        self,
        phase: str | None = None,
        *,
        why: str | None = None,
        signed_in: bool | None = None,
    ) -> None:
        """Move to `phase`, for the reason `why` or for none, and note
        whether the computer is signed in when that is known."""
        fields = self._fields
        if phase == STOPPED and why in NO_SIGN_IN:
            # A sign-in the daemon had, and the platform then refused or
            # took away, is none that stands.
            signed_in = False
        if signed_in is not None and fields["signed_in"] != signed_in:
            fields["signed_in"] = signed_in
            self._changed = True
        if phase is None or (fields["phase"], fields["why"]) == (phase, why):
            return
        if fields["phase"] != phase:
            fields["since"] = self._clock()
        fields["phase"], fields["why"] = phase, why
        self._changed = True

    @contextlib.contextmanager
    def reading_the_keychain(self) -> Iterator[None]:
        """Say, at once, that the daemon waits for the keychain, and keep
        the state young for as long as the read inside takes.

        For a read made on the daemon's own thread before its event loop
        writes anything (the audit log's key, as the daemon is built). The
        keychain may ask a person first, and the read then lasts as long as
        the person takes. Nothing wrote the state meanwhile, so ten seconds
        into a question on the screen every reader took a daemon that ran
        for one that did not. The writes here are made by a thread of their
        own, which the read does not hold: it waits outside Python. They
        go through the one writer (_write), so none lands beside another's
        or after the last word of a daemon that has closed."""
        before = self._fields["why"]
        self._fields["why"] = KEYCHAIN
        self._write(self._payload())
        over = threading.Event()

        def keep_it_young() -> None:
            while not over.wait(HEARTBEAT_SECONDS):
                self._write(self._payload())

        keeping = threading.Thread(
            target=keep_it_young, name="autogpt-shim-keychain-wait", daemon=True
        )
        keeping.start()
        try:
            yield
        finally:
            over.set()
            keeping.join(CLOSE_WAIT_SECONDS)
            if self._fields["why"] == KEYCHAIN:
                self._fields["why"] = before
            self._write(self._payload())

    def waits_for_the_keychain(self, waiting: bool) -> None:
        """Say that a read of the keychain is what the daemon waits for, or
        that it no longer is. For a read the event loop is not held by,
        which goes on writing the state: said once the read has taken
        longer than a keychain that answers by itself
        (KEYCHAIN_SAID_AFTER_SECONDS). Only of a daemon that is starting or
        connecting: one that is connected, paused or stopped says that."""
        fields = self._fields
        if waiting and fields["phase"] in (STARTING, CONNECTING) and fields["why"] != KEYCHAIN:
            self._why_before_the_keychain = fields["why"]
            fields["why"] = KEYCHAIN
            self._changed = True
        elif not waiting and fields["why"] == KEYCHAIN:
            fields["why"] = self._why_before_the_keychain
            self._changed = True

    def computer_use_works(self, problem: str | None = None) -> None:
        """Say that computer use works, or why it doesn't (`problem`, a
        word of NO_COMPUTER_USE): what the daemon found when it last
        decided whether to offer it."""
        if self._fields["computer_use_problem"] != problem:
            self._fields["computer_use_problem"] = problem
            self._changed = True

    @property
    def computer_use_problem(self) -> str | None:
        """Why computer use is not working, as last said, or None."""
        problem = self._fields["computer_use_problem"]
        return problem if isinstance(problem, str) else None

    def set_command_load(
        self, running: int, waiting: int, cpu_percent: float | None, max_cpu_percent: int | None
    ) -> None:
        """What work_limits holds: a change in the counts is written at once,
        one in the load at the next heartbeat (a load that moves every second
        would write every second)."""
        counts = (running, waiting)
        if counts != (self._fields["commands_running"], self._fields["commands_waiting"]):
            self._fields["commands_running"], self._fields["commands_waiting"] = counts
            self._changed = True
        self._fields["cpu_percent"] = None if cpu_percent is None else round(cpu_percent)
        self._fields["max_cpu_percent"] = max_cpu_percent

    def work_started(self) -> None:
        """A chat's request is being handled."""
        self._working += 1
        self._changed = self._changed or self._working == 1

    def work_ended(self) -> None:
        self._working = max(self._working - 1, 0)
        self._fields["last_work_at"] = self._clock()
        self._changed = self._changed or self._working == 0

    async def tick(self) -> Asked:
        """Write the state if it changed or a heartbeat is due, and say
        what is asked of the daemon. The file work is done in threads: a
        home folder that stalls holds the heartbeat, not the daemon.

        The write has a thread of its own, and the look for the pause and
        the stop another: behind a write that stalled, no look was made,
        and a pause set meanwhile left the daemon connected and working.
        One write at a time: while one hasn't ended, the state waits."""
        due = self._changed or self._monotonic() - self._written_at >= HEARTBEAT_SECONDS
        written: concurrent.futures.Future[None] | None = None
        if due and (self._write_under_way is None or self._write_under_way.done()):
            payload = self._payload()
            self._changed = False
            written = self._write_under_way = _in_a_thread_of_its_own(lambda: self._write(payload))
        return await asyncio.wrap_future(_in_a_thread_of_its_own(lambda: self._look(written)))

    def _write(self, payload: bytes) -> None:
        with self._writing:
            if not self._closed:
                self._put(payload)

    def _look(self, written: concurrent.futures.Future[None] | None) -> Asked:
        if written is not None:
            # Done in no time as a rule, so that what a tick wrote is there
            # when the tick returns. One that stalls is waited for this
            # once, and the ticks after it look without waiting.
            with contextlib.suppress(concurrent.futures.TimeoutError):
                written.result(timeout=WRITE_WAIT_SECONDS)
        seen = pause_set(self.where)
        if seen is not None:
            self._paused = seen
            self.pause_known = True
        return Asked(
            paused=self._paused,
            stop=stop_asked(self.where, self._pid),
            if_idle=stop_if_idle_asked(self.where, self._pid, self.run),
        )

    def stands(self, ask: IdleStop) -> bool:
        """Whether `ask` is still waited for, by this computer's clock."""
        return self._clock() <= ask.by

    def decline(self, ask: IdleStop) -> None:
        """Say no to `ask`: something is using this computer. In a thread,
        and not waited for: the asker takes no answer for a no as well,
        only later."""

        def answer() -> None:
            try:
                write_file(self.where / "not-idle", ask.id.encode("ascii"))
            except OSError as exc:
                logger.debug("Could not answer a stop asked for if idle: %s", exc)

        _in_a_thread_of_its_own(answer)

    def accept(self, ask: IdleStop) -> None:
        """Say yes to `ask`: nothing is using this computer, and the daemon
        stops for it. Said in the daemon's last word, once it has stopped
        (close), and nowhere before: its asker goes by a daemon that has
        ended."""
        self._accepted = ask

    def close(self, why: str) -> None:
        """The daemon's last word, and the lock let go.

        A stop that is the daemon's yes to an ask (accept) is said as
        that: the reason is IDLE, and the word names the ask. A daemon
        that said yes and then ended for something else (a failure on its
        way out) says that instead, and has not said yes."""
        if self._accepted is not None and why == "stopped":
            why = IDLE
            self._fields["answered"] = self._accepted.id
            self.said_yes = True
        self.set(STOPPED, why=why)
        self._working = 0
        # After a write that is under way, so that it can't land on top of
        # this one. Not waited for without end: a home folder that stalls
        # must not hold the daemon's stop.
        if not self._writing.acquire(timeout=CLOSE_WAIT_SECONDS):
            # Still writing. Two writes at once could leave either on top,
            # so the last word isn't written, and the lock is kept until
            # the process ends, which is after that write: it then can't
            # land on the next daemon's state. A reader sees a state whose
            # process is gone, and says the daemon isn't running.
            self._closed = True
            logger.warning("The daemon's last word wasn't written: a write is still under way")
            return
        self._closed = True
        payload = self._payload()

        def last_word() -> None:
            try:
                self._put(payload)
            finally:
                self._writing.release()

        # In a thread as well, and waited for no longer: written here, a
        # last word that stalled held the daemon's stop for as long as the
        # folder didn't answer, with the lock.
        try:
            _in_a_thread_of_its_own(last_word).result(timeout=CLOSE_WAIT_SECONDS)
        except concurrent.futures.TimeoutError:
            # The lock is kept here too, until the process ends: the write
            # then can't land on the state of a daemon started since.
            logger.warning("The daemon's last word may not be written: its write is under way")
            return
        lock, self._lock = self._lock, None
        if lock is not None:
            with contextlib.suppress(OSError):
                _unlock(lock)
            lock.close()

    def _payload(self) -> bytes:
        held = {
            "v": STATE_VERSION,
            "pid": self._pid,
            "run": self.run,
            "written_at": self._clock(),
            "busy": self._working > 0,
            **self._fields,
        }
        self._written_at = self._monotonic()
        return json.dumps(held, sort_keys=True).encode("utf-8")

    def _put(self, payload: bytes) -> None:
        try:
            write_file(self.where / "status.json", payload)
        except OSError as exc:
            # A reader had it open (Windows), or the disk is full: the next
            # tick writes again, and a reader goes by the file's age.
            logger.debug("Could not write the local state: %s", exc)
            self._changed = True


__all__ = [
    "ANSWER_SECONDS",
    "CONNECTED",
    "CONNECTING",
    "HEARTBEAT_SECONDS",
    "IDLE",
    "IN_USE_SECONDS",
    "KEYCHAIN",
    "KEYCHAIN_SAID_AFTER_SECONDS",
    "NOT_RUNNING",
    "NO_COMPUTER_USE",
    "NO_SIGN_IN",
    "PAUSED",
    "STALE_SECONDS",
    "STARTING",
    "STOPPED",
    "TICK_SECONDS",
    "WHY",
    "AlreadyRunning",
    "Asked",
    "DaemonState",
    "IdleStop",
    "State",
    "ask_to_stop",
    "ask_to_stop_if_idle",
    "declined",
    "describe",
    "folder",
    "is_paused",
    "on_or_off",
    "pause_set",
    "own_folder",
    "pause",
    "process_runs",
    "read",
    "resume",
    "stop_asked",
    "stop_if_idle_asked",
    "stopped_for",
    "take_lock",
    "withdraw_stop_if_idle",
    "write_file",
]
