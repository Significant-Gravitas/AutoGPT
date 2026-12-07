"""What the tray program does, whichever OS draws its tray.

It keeps the daemon running as a child process (Keeper), by the rules the
Windows task's supervisor has: supervise.supervise decides after each
exit, so the two can't come to differ. It reads what the daemon says of
itself each second (local_state) and has the OS's tray (a Shell) show
model.view of it. And it does what a person chooses in the menu.

One or the other, never both: the tray program takes the place of a
service `autogpt-shim install` set up (Tray._take_the_services_place),
and a daemon started some other way keeps the connection while the tray
program's own doesn't start (local_state's lock).

Signing in and out are the command line's own `auth` and `revoke`, run as
the daemon is: the tray program holds no token and reads no keychain.

Where Setup installed the program (Windows), it also keeps itself up to
date (updates.py), says so once after the install (Tray._welcome), and is
started by Setup and the updater for a few things besides (hooks.py).

On a Mac the program is the app in the menu bar (macos.py). It is opened
from wherever it was put, with no installer's note to say which start is
the first, so the start that says it is here is the first one on an
account whose window a person has answered (hooks.started_before,
hooks.note_started).
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from .. import install, local_state, packaged, supervise
from ..config import ConfigFileError, load_config
from . import hooks, model, updates
from .model import Action, Asked, Doing, Facts, View
from .updates import Updates
from .walk import Shown, Walk

logger = logging.getLogger(__name__)

# How long the daemon gets to stop once it is asked, before it is ended,
# and how often it is asked meanwhile.
STOP_SECONDS = 10.0
STOP_AGAIN_SECONDS = 1.0
# What a daemon is taken to have exited with that stopped for an ask to
# stop if nothing was using the computer which the program no longer waited
# on (Keeper._takes_the_yes): a code its supervisor starts it again after.
START_AGAIN = 75
# How long `--quit` waits for the tray program that runs to be gone.
QUIT_SECONDS = 30.0
# Past this size a log is set aside, once, when the tray program starts.
LOG_BYTES = 5 * 1024 * 1024
# No console window for anything the tray program starts (Windows).
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# How long the first start's dialog waits for the daemon to say whether
# this computer is signed in, and for something else that is under way to
# end before it starts the sign-in a person chose there.
FIRST_WORD_SECONDS = 10.0

SIGN_IN_FAILED = "The sign-in didn't finish. Choose Sign in to try again."
# Said of the menu's switch that was chosen, by its name there.
SETTING_NOT_SAVED = (
    "The {} setting couldn't be saved. It is as you set it now, and may be as it "
    "was before the next time AutoGPT starts."
)
# The menu's two switches: the name each has in the program's own settings
# file (tray.json), the option that starts the daemon without it, its
# entry in the menu, and the setting of the daemon's that it is.
_SWITCHES = {
    Action.COMPUTER_USE: (
        "computer_use",
        "--disable-computer-use",
        model.COMPUTER_USE,
        "enable_computer_use",
    ),
    Action.COMMANDS: ("commands", "--disable-shell", model.COMMANDS, "enable_shell"),
}
# Beside the two switches in the program's own settings file: the name of
# an autostart entry that was there and could not be read, for which both
# switches were turned off (Tray._hold_off_beside_a_service_not_read).
SERVICE_SEEN = "service_not_read"
# How often the program's own settings are read before they are given up
# as unreadable, and how long is waited between two tries: a file that
# another program has open this moment (Windows) can be read the next.
SAVED_TRIES = 5
SAVED_PAUSE_SECONDS = 0.1
SIGN_OUT_FAILED = "Couldn't sign out. Check the connection to AutoGPT, then try again."
# Said where an update a person chose in the menu did not go in: the menu
# goes back to offering it, and would say nothing of why.
UPDATE_AFTER_A_LOOK = (
    "AutoGPT is looking for a newer version right now, so the update was not installed. "
    "Choose it again in a moment."
)
UPDATE_OTHER_STAYS = (
    "This computer's connection to AutoGPT, which was started outside this app, did not "
    "stop, so the update was not installed. Stop it where it was started, then choose "
    "the update again."
)
UPDATE_NOT_INSTALLED = (
    "The update could not be installed just now. AutoGPT goes on as it was, and tries "
    "again later. Open logs, in the menu, has what kept it."
)
START_AT_LOGIN_FAILED = "Couldn't change whether AutoGPT starts at login."

_DOING = {
    Action.SIGN_IN: Doing.SIGNING_IN,
    Action.SIGN_OUT: Doing.SIGNING_OUT,
    Action.UPDATE: Doing.UPDATING,
}


class CantStartAtLogin(Exception):
    """Why an OS's tray can't have the program start at login, in words
    for the person who asked for it."""


class Shell(Protocol):
    """What an OS's tray does for the program."""

    # Whose manner the program speaks in and arranges its menu in.
    manner: model.Manner

    def show(self, view: View) -> bool:
        """Draw the icon, its tooltip and the menu. False while the OS has
        nowhere to put an icon (no taskbar yet): it is shown again later."""

    def confirm(self, title: str, text: str) -> bool:
        """Ask a yes-or-no question in a plain dialog."""

    def tell(self, title: str, text: str) -> None: ...

    def ask(self, asked: Asked) -> str | None:
        """Ask a question with buttons of its own: the one chosen, or None
        for a dialog closed without one."""

    def open_folder(self, folder: Path) -> None: ...

    def start_at_login(self) -> bool | None:
        """Whether the tray program starts at login; None where it can't
        be set."""

    def why_not_at_login(self) -> str | None:
        """Why the program, as it was started, could not be set to start
        at login, in words for a person; None when it could. Nothing is
        changed by asking."""

    def at_login_by_itself(self) -> bool:
        """Whether a first start may turn start at login on with nobody
        asked: where the program is kept as an installed one is. Not from
        a folder it was only unpacked or downloaded to (macOS: outside the
        Applications folders), where an entry would name a place the
        program may not stay in."""

    def set_start_at_login(self, on: bool) -> None:
        """CantStartAtLogin where it can't be turned on for a reason a
        person can do something about, and OSError where the OS refused."""

    def own(self, pid: int) -> None:
        """Have the OS end process `pid`, and what it started, when the
        tray program ends, however it ends."""

    def leave_running(self, pid: int) -> None:
        """Take that back for what process `pid`, which has ended, left
        running: it runs on, also after the tray program."""

    def run(self, tick: Callable[[], None], chosen: Callable[[Action], None]) -> None:
        """Run until quit: `tick` about once a second, and `chosen` with
        the action of a menu entry a person picked."""

    def quit(self) -> None: ...


class Walks(Protocol):
    """What a Mac's tray does besides, for the window that says what macOS
    has to allow (walk.py). An OS's tray that has no such window has no
    `walk`, and the program then has no such step."""

    def walk(self, shown: Shown | None, pressed: Callable[[str], None]) -> None:
        """Show `shown` in the window, in place of what it held, and open
        the window where it is not up; None takes it away. `pressed` is
        called on the thread that draws: with a row's need for the row's
        button, the title of a button under the rows, and "" for a window
        closed by the button in its corner."""


class Keeper:
    """Keeps the daemon running: a child process, started again after each
    exit that supervise's rules say to, until one that means stop or until
    `stop`. A thread of its own waits on the child, since the OS's tray
    has the main one."""

    def __init__(
        self,
        command: Callable[[], list[str]],
        where: Path,
        logs: Path,
        *,
        popen: Callable[..., Any] = subprocess.Popen,
        shell: Shell | None = None,
    ) -> None:
        self._command = command
        self._where = where
        self._logs = logs
        self._popen = popen
        # The OS's tray, for what it does with a daemon's processes (own,
        # leave_running); none where a test keeps a daemon with no OS
        # behind it.
        self._shell = shell
        self._starting = threading.Lock()
        self._closed = False
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._process: Any = None
        # The process of the daemon that was started last, also once it
        # has ended (is_its_daemon).
        self._started: int | None = None
        # One ask to stop if nothing is using the computer at a time.
        self._asking = threading.Lock()
        # Held for the two below, by the thread that waits for the answer
        # to such an ask and by the one that keeps the daemon.
        self._answers = threading.Lock()
        # The daemon that is asked, and the ask, while its answer is
        # waited for (stop_if_idle).
        self._waited: tuple[Any, local_state.IdleStop] | None = None
        # The ask that daemon stopped for, by its own last word, if it did
        # while that ask was waited for.
        self._yes: local_state.IdleStop | None = None

    @property
    def keeping(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def runs(self) -> bool:
        """Whether a daemon runs this instant: not between two runs of one
        that is being started again."""
        process = self._process
        return process is not None and process.poll() is None

    def is_its_daemon(self, pid: int) -> bool:
        """Whether process `pid` is the daemon this last started, running
        or ended: whose word a state is, where the state names `pid`."""
        return self._started is not None and pid == self._started

    def start(self) -> None:
        with self._starting:
            if self.keeping or self._closed:
                return
            stop = self._stop = threading.Event()
            self._thread = threading.Thread(
                target=self._keep, args=(stop,), name="keeps-the-daemon", daemon=True
            )
            self._thread.start()

    def _keep(self, stop: threading.Event) -> None:
        try:
            supervise.supervise(lambda: self._run(stop), stop)
        except Exception:
            # The shim beside the tray program is gone, say, or a log can't
            # be opened: the tray then shows that nothing is connected.
            logger.exception("The daemon could not be started")

    def stop(self, *, for_good: bool = False) -> None:
        """Stop the daemon and wait until it has gone. `for_good` when the
        program quits: nothing still under way starts it again."""
        with self._starting:
            self._closed = self._closed or for_good
            self._stop.set()
            # An ask to stop if nothing is using the computer that is still
            # waited for: nobody takes its answer now. Taken back here as
            # well as by its asker, whose thread a program that is quitting
            # doesn't wait for.
            with self._answers:
                waited = self._waited
            if waited is not None:
                local_state.withdraw_stop_if_idle(self._where, waited[1])
            self._end(self._process)
            if self._thread is not None:
                self._thread.join()
            self._thread = None

    def stop_if_idle(self, quiet: float) -> bool:
        """Ask the daemon to stop if nothing has been using this computer
        for `quiet` seconds, and say whether it has ended for that: True
        once it has, and is not started again.

        Whether anything is using the computer is the daemon's own to say
        (local_state.ask_to_stop_if_idle): what it writes of itself is a
        moment old, and a daemon stopped on the strength of that had a
        request cut off that began in between. One that says no, or gives
        no answer in the time, is left running.

        True only for a daemon that said yes: it ended with the code that
        says it stopped because nothing was using the computer
        (supervise.IDLE_STOP), and its last word, where it could be
        written, names this ask (_takes_the_yes). One that ended for
        anything else while it was asked (it was told to stop, its sign-in
        was taken away, another copy took its connection) has not said so,
        however cleanly it ended.

        The ask is for the daemon that runs now, by its process and by the
        name it gave this run of itself, and is taken back when this
        returns, whatever the answer was."""
        with self._asking:
            process, stop = self._process, self._stop
            if process is None or process.poll() is not None:
                # None to ask, so none that said yes: not between two runs
                # of one that is being started again, and not one that
                # ended a moment ago for a reason of its own (another copy
                # took its connection, say, and may be in use). What there
                # is then is the caller's to look at afresh.
                return False
            said = None
            for _unread in range(local_state.REPLACE_TRIES):
                said = local_state.read(self._where)
                if said is not None:
                    break
                # None yet, or one that is being replaced this instant
                # (Windows): looked at again before the ask is put off.
                time.sleep(0.02)
            if (
                said is None
                or said.pid != process.pid
                or said.phase == local_state.STOPPED
                or said.run is None
            ):
                # It has not said yet which run of it this is, and its
                # process's number alone is not asked: a later process can
                # have that.
                return False
            try:
                with self._answers:
                    ask = local_state.ask_to_stop_if_idle(self._where, process.pid, said.run, quiet)
                    self._waited, self._yes = (process, ask), None
            except OSError as exc:
                logger.warning("The daemon could not be asked to stop if it is idle: %s", exc)
                return False
            try:
                self._wait_for_an_answer(process, ask, stop)
            finally:
                # However the wait ended. From here on a stop for this ask
                # is one nobody waits for (_takes_the_yes).
                local_state.withdraw_stop_if_idle(self._where, ask)
                with self._answers:
                    self._waited = None
                    yes = self._yes is ask
            if not yes:
                return False
            # Whether it is started again is the supervisor's rule, which
            # the thread that keeps it applies: not after a stop.
            thread = self._thread
            if thread is not None:
                thread.join(STOP_SECONDS)
            return not self.keeping

    def _wait_for_an_answer(
        self, process: Any, ask: local_state.IdleStop, stop: threading.Event
    ) -> None:
        """Wait until the daemon has said no to `ask`, has ended, or has
        done neither in the time it has."""
        while process.poll() is None:
            if stop.is_set():
                # The program stops the daemon for something else: it quits.
                return
            if local_state.declined(self._where, ask):
                return
            now = time.time()
            if now > ask.by and local_state.withdraw_stop_if_idle(self._where, ask):
                # The daemon never came to it, and no longer takes it.
                logger.warning("The daemon gave no answer when asked to stop if it is idle")
                return
            if now > ask.by + STOP_SECONDS:
                # Taken, with no word since: a no that couldn't be written,
                # or a stop that is taking long. If it stops yet for this
                # ask, nothing has taken its place, and it is started again.
                logger.warning("The daemon neither stopped nor said that this computer is in use")
                return
            time.sleep(0.05)
        # Ended. Why is its last word's to say, which the thread that keeps
        # it reads before it lets go of the process.
        give_up = time.monotonic() + STOP_SECONDS
        while self._process is process and time.monotonic() < give_up:
            time.sleep(0.005)
        with self._answers:
            said_yes = self._yes is ask
        if not stop.is_set() and not said_yes:
            logger.warning(
                "The daemon ended while it was asked to stop if it is idle, and not for that"
            )

    def _takes_the_yes(self, process: Any) -> bool:
        """Whether the yes the daemon just ended with (supervise.IDLE_STOP:
        it stopped because it was asked to if nothing was using the
        computer, and nothing was) is the answer stop_if_idle waits on. It
        is then noted here, under the lock stop_if_idle gives up under, and
        the daemon stays stopped for the update. Otherwise nobody waits on
        it (the program gave up on the ask, or the yes was to an ask
        before this one): no update takes the daemon's place, and it is
        started again.

        Which ask it answered is in its last word. Where that could not be
        written (a home folder that stalls, a full disk), the yes stands
        all the same: the daemon decided that nothing was using the
        computer, and stopped. Left to the last word alone, such a daemon
        had stopped for an update that then never went in, and nothing
        started it again."""
        answered = local_state.stopped_for(self._where, process.pid)
        with self._answers:
            waited = self._waited
            if waited is None or waited[0] is not process:
                return False
            if answered is not None and answered != waited[1].id:
                return False
            self._yes = waited[1]
            return True

    def _run(self, stop: threading.Event) -> int:
        """One run of the daemon, to its exit code. What it prints goes to
        the logs a service manager's daemon writes."""
        if stop.is_set():
            return 0
        # Before each run, while no daemon has the logs open: a tray
        # program stays up for weeks.
        _set_large_logs_aside(self._logs)
        with open_logs(self._logs) as (out, err):
            process = self._process = self._popen(
                self._command(),
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                creationflags=NO_WINDOW,
            )
            self._started = process.pid
            try:
                try:
                    if self._shell is not None:
                        self._shell.own(process.pid)
                except OSError as exc:
                    logger.warning("The daemon may outlive the tray program: %s", exc)
                if stop.is_set():
                    # Asked while the process was being made.
                    self._end(process)
                code = int(process.wait())
                if code == supervise.IDLE_STOP:
                    if self._takes_the_yes(process):
                        return 0
                    logger.info("The daemon stopped for an update nobody waits with: starting it")
                    return START_AGAIN
                return code
            finally:
                self._process = None
                self._settle(process)

    def _settle(self, process: Any) -> None:
        """Let go of what a daemon that has ended left running, which the
        OS would end with the tray program (Shell.own).

        However it ended: stopped when it was asked, ended because it
        didn't, crashed, or ended from outside. What it had under way is
        not among what is left. A command ends with its daemon, on Windows
        by the command's own job (windows_jobs), and one the daemon
        stopped in order is gone already. What is left is what was started
        for a person to keep (an app that computer use opened, a program a
        command started to outlive it), which a daemon under a service
        manager leaves running too: it runs on from here, whatever becomes
        of the tray program. Quitting the tray program, or an update of
        it, must not close a person's document.

        Each daemon's when that daemon ends, and not at the tray program's
        end, which may be weeks away, behind many daemons.

        One that is still running (this is left by an error, then) stays
        as it is: the OS ends it with the tray program."""
        if self._shell is None or process.poll() is None:
            return
        try:
            self._shell.leave_running(process.pid)
        except OSError as exc:
            logger.warning("What the daemon left running ends with the tray program: %s", exc)

    def _end(self, process: Any) -> None:
        """Ask the daemon to stop as its service manager's signal would
        (Windows has none), and end it if it hasn't by STOP_SECONDS."""
        if process is None or process.poll() is not None:
            return
        give_up = time.monotonic() + STOP_SECONDS
        while True:
            # Asked again each second. A daemon that is only starting takes
            # away a stop it finds in its folder, for an earlier daemon's:
            # one asked for in that moment was lost, and the daemon was
            # ended the hard way ten seconds later. One that has taken a
            # stop takes no second one (ShimDaemon._do_as_asked).
            with contextlib.suppress(OSError):
                local_state.ask_to_stop(self._where, process.pid)
            try:
                process.wait(min(STOP_AGAIN_SECONDS, max(give_up - time.monotonic(), 0.0)))
                return
            except subprocess.TimeoutExpired:
                if time.monotonic() >= give_up:
                    process.terminate()
                    return


@contextlib.contextmanager
def open_logs(logs: Path) -> Any:
    """The two files a daemon's output is added to, as under a service
    manager (install.default_stdout_log)."""
    logs.mkdir(parents=True, exist_ok=True)
    out, err = install.default_stdout_log().name, install.default_stderr_log().name
    with open(logs / out, "ab") as stdout, open(logs / err, "ab") as stderr:
        yield stdout, stderr


class Tray:
    """The program behind the tray: `tick` and `choose` are what a Shell
    calls, on the thread that draws. Anything that waits (a sign-in in the
    browser, the daemon stopping) runs in a thread of its own, one thing at
    a time, and the menu says what is under way meanwhile."""

    def __init__(
        self,
        shell: Shell,
        arguments: Sequence[str],
        where: Path,
        *,
        own: Path,
        logs: Path,
        popen: Callable[..., Any] = subprocess.Popen,
        remove_service: Callable[[], install.Uninstalled] = install.uninstall_autostart,
        service_arguments: Callable[[], Sequence[str] | None] = install.autostart_arguments,
        service_seen: Callable[[], str | None] = install.autostart_entry_seen,
        service_beside: Callable[[], str | None] = functools.partial(
            install.autostart_entry_seen, beside=True
        ),
        clock: Callable[[], float] = time.time,
        updates: Updates | None = None,
        first_start: bool = False,
        greeted: Callable[[], None] | None = None,
        computer_use_fixed: bool | None = None,
        commands_fixed: bool | None = None,
        looks: dict[str, Any] | None = None,
    ) -> None:
        self.shell = shell
        # The OS's own manner: the order of its menu, and the words and
        # the parts of the first start's window (model.Manner).
        self._manner = shell.manner
        # How the program keeps itself up to date, where Setup installed it.
        self.updates = updates
        # The first start since Setup: start at login is turned on, and a
        # dialog says where the icon is.
        self._first_start = first_start
        # What to do once the first start's window has been answered, where
        # a first start is one because none was answered before (main).
        self._greeted = greeted
        # The question a dialog is showing, for a check without a mouse.
        self._asking: Asked | None = None
        # How many dialogs of the program's are up, the first start's
        # counted from the start that will show it (_a_dialog): while there
        # is one, no version is put in place unasked.
        self._dialogs_up = 0
        self._counting = threading.Lock()
        # Handed over to the updater: nothing more is started or drawn.
        self._leaving = False
        # The daemon's state folder, and the tray program's own.
        self.where, self.own, self.logs = where, own, logs
        self._arguments = list(arguments)
        self._popen = popen
        self._remove_service = remove_service
        self._service_arguments = service_arguments
        self._service_seen = service_seen
        self._service_beside = service_beside
        # The autostart entry that is there and whose command could not be
        # read or worked out, as the last look found it: its name
        # (install.autostart_entry_seen). None with no such entry, and
        # where this OS's entry is no file (Windows).
        self._service_not_read: str | None = None
        # Whether switches were turned off for such an entry, and that is
        # neither said nor written down yet: both happen at once, in the
        # first start's window or in a dialog of its own, once it is true
        # of the connection this computer has
        # (_says_what_is_off_for_a_service). Until then they are off for
        # this run alone. Set and taken under the lock below: the thread
        # that meets the entry and the tick that says it are two.
        self._off_for_service_not_read = False
        self._saying_of_a_service = threading.Lock()
        # Which of commands and computer use the autostart service for this
        # program's address runs without, as its command was last read
        # (_the_service_is_for_this_address): None with no such service.
        self._service_runs_without: frozenset[str] | None = None
        # Whether that last reading could tell: that there is no service,
        # or what its command comes to. Not where the service manager could
        # not be asked, or the command could not be read.
        self._service_was_read = False
        # The switches such a service holds off for as long as it is there:
        # the menu greys them, as it does what the computer's settings turn
        # off, since the service says it again at every start.
        self._held_by_service: set[Action] = set()
        # Whether what the switches are was not written down the last time
        # that was tried (_keep): tried again before a service is removed,
        # and when the program ends.
        self._unsaved = False
        self._clock = clock
        # The program's own settings, kept beside the daemon's state:
        # computer use and commands are on unless one is held off here,
        # and the daemon is started without the ones that are
        # (_daemon_command). Held off is what a person turned off in the
        # menu, what a service this program took the place of ran without,
        # and both where settings that are there can't be read, since they
        # may hold such a choice (the person is told: _start). Nothing
        # turns one of these back on but a person choosing it in the menu.
        saved = _saved(where)
        self._settings_not_read = saved is None
        self._on = {action: _kept_on(saved, name) for action, (name, *_rest) in _SWITCHES.items()}
        # The entry both switches were last turned off for, as kept.
        seen = saved.get(SERVICE_SEEN) if saved is not None else None
        self._service_held_for: str | None = seen if isinstance(seen, str) else None
        # What the settings the daemon reads for itself (a config file, the
        # environment) say of each, on or off. Off there is off, and the
        # menu can't change it. On there is what a computer has anyway: it
        # keeps the menu from turning one off, and takes nothing back that
        # is held off here.
        self._fixed = {Action.COMPUTER_USE: computer_use_fixed, Action.COMMANDS: commands_fixed}
        # Signed out from the menu: the daemon's last word predates that.
        self._signed_out = False
        self._doing: Doing | None = Doing.STARTING
        # Held to look at what is under way and to say what is now (_begin).
        self._one_at_a_time = threading.Lock()
        self._ended = False
        # Held while a command is started, and while quitting looks for one.
        self._commands = threading.Lock()
        self._command_process: Any = None
        self._said: tuple[View, bool, Asked | None] | None = None
        # Whether what the tray shows was written down the last time.
        self._kept = False
        self.keeper = Keeper(self._daemon_command, where, logs, popen=popen, shell=shell)
        # A Mac's step for what macOS has to allow, where the OS's tray
        # draws its window: `looks` is how it finds out, for a test.
        self._walk: Walk | None = None
        self._walked: dict[str, Any] | None = None
        draws: Callable[..., None] | None = getattr(shell, "walk", None)
        if self._manner is model.Manner.MAC and draws is not None:
            self._walk = Walk(
                lambda shown: draws(shown, self._walk_pressed),
                own=own,
                where=where,
                sign_in=lambda: self.choose(Action.SIGN_IN),
                **(looks or {}),
            )

    def _daemon_command(self) -> list[str]:
        """`start`, without each switch that is held off here, whatever
        the computer's own settings say of it. The option that turns one
        off outranks a config file or a variable that turns it on, for the
        daemon as for any `start`: so what is held off is off. Nothing is
        said of a switch that is not held off: the daemon reads the
        settings, which may turn it off themselves."""
        off = [
            option for action, (_name, option, *_rest) in _SWITCHES.items() if not self._on[action]
        ]
        return supervise.daemon_command([*self._arguments, "start", *off])

    def _fixed_for(self, action: Action) -> bool | None:
        """What the menu takes as fixed for a switch: off where a service
        that is still there holds it off, else what the computer's own
        settings say of it."""
        return False if action in self._held_by_service else self._fixed[action]

    def _in_the_menu(self, action: Action) -> bool:
        """Whether choosing the switch's entry changes anything: not where
        something fixes it off, and not where the computer's settings turn
        it on and it is on. Where they turn it on and it is held off here,
        the entry is what turns it on."""
        fixed = self._fixed_for(action)
        return fixed is None or (fixed is True and not self._on[action])

    def _allowed(self) -> model.Allowed:
        """What the daemon this program starts lets AutoGPT do, for the
        first start's dialog."""

        def on(action: Action) -> bool:
            return self._on[action] and self._fixed_for(action) is not False

        return model.Allowed(
            computer_use=on(Action.COMPUTER_USE),
            commands=on(Action.COMMANDS),
            computer_use_in_menu=self._in_the_menu(Action.COMPUTER_USE),
            commands_in_menu=self._in_the_menu(Action.COMMANDS),
        )

    def begin(self) -> None:
        self._say(None, False)
        self._in_a_thread(self._start)

    def _start(self) -> None:
        # Turned on with nobody asked only where the program is kept as an
        # installed one is: an entry would otherwise name a folder it was
        # unpacked or downloaded to. Elsewhere it stays off until a person
        # chooses it.
        by_itself = self._first_start and self.shell.at_login_by_itself()
        not_at_login = self._take_the_services_place(at_login=by_itself)
        if self._first_start and not by_itself and not_at_login is None:
            # Where it could not be turned on at all from here, the first
            # start says so, with what to do: nothing else would. Only
            # where taking the service's place had nothing to say: what
            # that came to is never replaced by this.
            not_at_login = self.shell.why_not_at_login()
        self.keeper.start()
        if self._first_start:
            # The first start's dialog says whether the program now starts
            # at login. In a thread of its own, and not as something under
            # way: the menu is there to be used while the dialog stands.
            #
            # Counted as up from here, though it waits a moment for the
            # daemon's first word: a version that was fetched meanwhile
            # would go in between that word and the dialog, and the program
            # that the updater starts is at no first start.
            welcome = threading.Thread(
                target=self._welcome, args=(not_at_login,), name="first-start", daemon=True
            )
            self._count_dialogs(1)
            try:
                welcome.start()
            except BaseException:
                self._count_dialogs(-1)
                raise
        else:
            # Said once the daemon is starting: a dialog waits for its button.
            self._tell(not_at_login)
            if self._settings_not_read:
                # The first start's dialog says what is off, in its own
                # words; a later start says nothing, so this does.
                self._tell(model.settings_not_read(self._allowed()))

    def _welcome(self, not_at_login: str | None = None) -> None:
        """Once, at the first start after Setup: say that the program is
        here, where its icon is and that it now starts at login, or that
        it could not be made to (`not_at_login`, what turning that on came
        to), and start the sign-in if that is chosen."""
        try:
            self._wait(lambda: self.facts().signed_in is not None)
            # The tray's own reason is one a person can do something
            # about; that the OS refused is not.
            why = not_at_login if not_at_login != START_AT_LOGIN_FAILED else None
            # What is off for a service's entry that could not be read is
            # said here, in the one window. Not while a daemon this
            # program did not start has the connection: the window then
            # lists what that connection has, which is what this computer
            # lets AutoGPT do, and the rest is said once it is true.
            another = self._off_for_service_not_read and self._another_has_the_connection()
            off_for_service = not another and self._says_what_is_off_for_a_service()
            asked = model.welcome(
                signed_in=bool(self.facts().signed_in),
                starts_at_login=bool(self.shell.start_at_login()),
                could_not=not_at_login is not None,
                allowed=self._allowed_as_the_connection_has_it() if another else self._allowed(),
                manner=self._manner,
                why_not_at_login=why,
                service_not_read=off_for_service,
            )
            walk = self._walk
            if walk is not None and not another and self._allowed().computer_use:
                # On a Mac the window goes on, once the Mac is connected,
                # to what macOS has to allow: it stays up for a button
                # that connects, and is the walk's from there.
                asked = replace(asked, goes_on=frozenset({model.SIGN_IN_NOW, model.OK}))
            self._asking = asked
            try:
                chosen = self.shell.ask(asked)
            finally:
                self._asking = None
            if walk is not None and chosen in asked.goes_on and not self._ended:
                walk.take_over(asked, signing_in=chosen == model.SIGN_IN_NOW)
            self._note_greeted()
            if chosen == model.SIGN_IN_NOW and self._wait(lambda: self._doing is None):
                self.choose(Action.SIGN_IN)
        except Exception:
            logger.exception("The first start's dialog could not be shown")
        finally:
            # Counted since the start (_start).
            self._count_dialogs(-1)

    def _note_greeted(self) -> None:
        """The first start's window was shown and answered: it is not
        shown again. Noted only now, so that a start that ended before the
        window was answered is no first start that was had.

        Not from a place the program can't start at login from: there the
        window said to move the program, and its first start is had once
        it is opened from where it was moved to. Nor where the window
        closed because the program quit."""
        if self._greeted is None or self._ended:
            return
        if self.shell.why_not_at_login() is not None:
            return
        try:
            self._greeted()
        except OSError as exc:
            logger.warning("That the first start's window was answered could not be kept: %s", exc)

    def _another_has_the_connection(self, state: local_state.State | None = None) -> bool:
        """Whether a daemon this program did not start has the computer's
        connection: one a service started, or a terminal. This program's
        own daemon then ends at once (an address has one connection, by
        the lock in its state folder), and what runs is as the other was
        started.

        By the process that says so of itself, and not by whether this
        program keeps a daemon (model.other_connection): its own is kept
        for the moment it takes that one to find the other there."""
        if state is None:
            state = local_state.read(self.where, clock=self._clock)
        return state is not None and state.live and not self.keeper.is_its_daemon(state.pid)

    def _allowed_as_the_connection_has_it(self) -> model.Allowed:
        """What the daemon that has the connection lets AutoGPT do, by its
        own word, for a first start's window beside a connection this
        program did not start. Neither is the menu's to change there."""
        state = local_state.read(self.where, clock=self._clock)
        if state is None:
            return self._allowed()
        return model.Allowed(
            computer_use=state.computer_use,
            commands=state.commands,
            computer_use_in_menu=False,
            commands_in_menu=False,
        )

    def _says_what_is_off_for_a_service(self) -> bool:
        """Whether to say now that switches are off for a service's entry
        that could not be read: once, and it is written down with that
        (the switches as off, and which entry it was for), so that the
        entry is met as one from before at the next start.

        The caller says it. Where it could not be written down, the entry
        is met as a new one at the next start, and it is said again."""
        with self._saying_of_a_service:
            if not self._off_for_service_not_read:
                return False
            self._off_for_service_not_read = False
        self._service_held_for = self._service_not_read or None
        self._keep()
        return True

    def _tell_what_is_off_for_a_service(self, state: local_state.State | None) -> None:
        """At a tick: say, once, that switches were turned off for a
        connection set up in a terminal that could not be read, once this
        program's own daemon has said something of itself (that it runs,
        or why it stopped). Its connection is then the one this computer
        has, and its switches are what is on and off.

        Not before: while another daemon has the connection (the
        service's own, say, which a login may start first), "are off"
        would be said of a connection that runs as the terminal set it
        up, with entries in the menu that can't be chosen. Nor while a
        dialog is up, the first start's window among them."""
        if not self._off_for_service_not_read or self._dialogs_up > 0:
            return
        if state is None or not self.keeper.is_its_daemon(state.pid):
            return
        if not self._says_what_is_off_for_a_service():
            return
        said = model.service_not_read(self._allowed())
        threading.Thread(
            target=lambda: self._tell(said), name="says-what-is-off", daemon=True
        ).start()

    def _count_dialogs(self, change: int) -> None:
        with self._counting:
            self._dialogs_up += change

    @contextlib.contextmanager
    def _a_dialog(self) -> Iterator[None]:
        """For as long as a dialog of the program's is up: a person is at
        this computer, and the program does not end under their hands for
        a version it would put in place unasked (model.by_itself). Every
        dialog the program shows once it runs is shown inside this, or is
        counted as the first start's is."""
        self._count_dialogs(1)
        try:
            yield
        finally:
            self._count_dialogs(-1)

    def _confirm(self, title: str, text: str) -> bool:
        with self._a_dialog():
            return self.shell.confirm(title, text)

    def _show(self, text: str) -> None:
        with self._a_dialog():
            self.shell.tell(model.NAME, text)

    def _wait(self, holds: Callable[[], bool]) -> bool:
        """Wait for `holds`, for FIRST_WORD_SECONDS at most, and say
        whether it came before the program quit."""
        give_up = time.monotonic() + FIRST_WORD_SECONDS
        while not holds() and time.monotonic() < give_up and not self._ended:
            time.sleep(0.1)
        return holds() and not self._ended

    def _take_the_services_place(self, *, at_login: bool = False) -> str | None:
        """Stop and remove the service `autogpt-shim install` set up, if
        there is one, and start at login in its place (and with none, when
        `at_login` asks for it): two daemons for one computer would each
        end the other's connection. The lock keeps a second one from
        starting in any case; this keeps the service from being the one
        that wins at the next login.

        The answer is what to tell the person when the program couldn't be
        set to start at login: they asked for it, or had it until now.

        Where the program can't start at login as it was started, nothing
        is taken away: a service that is there stays what starts the
        connection at login, and this program shows its daemon. The same
        at a start from where the program is not set to start at login
        with nobody asked (Shell.at_login_by_itself): taking the service's
        place there would write an entry that names a folder the program
        was only unpacked to, or leave nothing to start the connection at
        login. A person who chooses Start at login there asks for it."""
        ours = self._the_service_is_for_this_address()
        if self._service_was_read:
            # What this reading finds takes the place of what an earlier
            # one found. Where the service's command could not be read
            # this time (Task Scheduler couldn't be asked, say), what it
            # held stays held: "can't be read" is not "gone", and a switch
            # that a service still holds off was the menu's to turn on.
            self._held_by_service = set()
        kept = True
        if self._service_not_read is not None:
            # An entry that is there and says nothing this program can
            # read. It stays (it is not known to be this address's), and
            # what it was set up without is not known either.
            kept = self._hold_off_beside_a_service_not_read(self._service_not_read)
        if ours and self._service_runs_without is not None:
            # Before anything else, and whatever comes of taking its
            # place: this program's daemon is for the same connection.
            kept = self._keep_off_what_the_service_runs_without(self._service_runs_without)
        cant = self.shell.why_not_at_login()
        if cant is not None:
            logger.warning("Any autostart service is left in place: %s", cant)
            return cant if at_login else None
        if not at_login and not self.shell.at_login_by_itself():
            logger.info(
                "Any autostart service is left in place: start at login was not asked for, "
                "and is not turned on by itself from where the program is"
            )
            return None
        if not kept:
            # What the service runs without is off for this run, and is
            # not written down for the next. The service stays, then: it
            # is found again at the next start, and says it again.
            # Removed, it would have left nothing to say so.
            logger.warning("The autostart service is left in place: its settings were not kept")
            return self._set_start_at_login(True) if at_login else None
        if not ours:
            # It connects this computer to another AutoGPT (someone's own
            # platform, say), and each address has a state and a lock of
            # its own: it is no second daemon for this program's
            # connection, and it is not this program's to remove. Taken
            # away, that computer lost its connection to its own platform,
            # and was connected to this program's at every login instead.
            return self._set_start_at_login(True) if at_login else None
        try:
            done = self._remove_service()
        except (OSError, ValueError) as exc:
            logger.warning("Could not look for an autostart service: %s", exc)
            done = None
        if done is not None and done.service.found:
            logger.info("Took the place of the autostart service: %s", done.service.said)
        if done is not None and done.may_still_run:
            logger.warning("The autostart service may still run: %s", done.service.problem)
        self._let_go_of_what_a_service_that_is_gone_held()
        if at_login or (done is not None and done.service.found):
            return self._set_start_at_login(True)
        return None

    def _the_service_is_for_this_address(self) -> bool:
        """Whether the autostart service, if there is one, connects to the
        AutoGPT this program is for. Also true where there is no service:
        nothing of another address is there to leave alone. False where its
        command can't be read, or names an address that can't be worked
        out: what can't be told to be this program's own stays.

        What such a service runs without is read in the same reading of
        its command, and kept for the caller (_service_runs_without). A
        second reading could fail where the first did not, and a service
        whose address was known and whose settings were not would have
        been taken for one that turns nothing off."""
        self._service_runs_without = None
        self._service_was_read = False
        self._service_not_read = None
        try:
            arguments = self._service_arguments()
        except (OSError, ValueError) as exc:
            logger.warning("The autostart service's command could not be read: %s", exc)
            self._service_not_read = self._entry_that_is_there()
            return False
        beside = self._entry_that_is_there(beside=True)
        if beside is not None:
            # An entry the reading above says nothing of: on a Mac, the
            # terminal's service under its earlier label, or one that
            # launchd has loaded though its file is gone. It may have been
            # set up without commands or computer use, and nothing here
            # can read that. So it is an entry that can't be read, with
            # whatever else is there: held for, and nothing is removed,
            # since removing the service takes that one with it.
            logger.warning("An autostart entry is there whose command is not read")
            whole = beside if arguments is None else self._entry_that_is_there()
            self._service_not_read = whole if whole is not None else beside
            return False
        if arguments is None:
            self._service_was_read = True
            return True
        read = read_command(arguments)
        self._service_was_read = read is not None
        if read is None:
            self._service_not_read = self._entry_that_is_there()
        if read is None or read[0] != self.where:
            logger.info(
                "The autostart service is for another AutoGPT address, and is left in place"
                if read is not None
                else "The autostart service's address could not be worked out; it is left in place"
            )
            return False
        self._service_runs_without = read[1]
        return True

    def _entry_that_is_there(self, *, beside: bool = False) -> str | None:
        """The name of the autostart entries that are there: asked once a
        command could not be read or worked out. With `beside`, of those
        the reading of the service's command does not cover, which is
        asked at every reading. None where there is none to be seen. Where
        the look itself failed, an entry with no name: one may be there,
        and "can't be told" is not "none"."""
        try:
            return self._service_beside() if beside else self._service_seen()
        except OSError as exc:
            logger.warning("Whether an autostart entry is there could not be looked up: %s", exc)
            return ""

    def _hold_off_beside_a_service_not_read(self, seen: str) -> bool:
        """An autostart entry is there, set up in a terminal, and this
        program can't read what it starts: not which AutoGPT it is for,
        and not whether it was set up without commands or computer use
        (`install --disable-shell`). "Can't be read" is never "turns
        nothing off": both switches are turned off here, as they are where
        the program's own saved settings can't be read. The entry itself
        stays as it is: it is not known to be this address's to replace.

        Off for this run from here on, whichever daemon has the
        connection. Said, and written down, once this program's own
        connection is the one the computer has (the first start's window,
        or _tell_what_is_off_for_a_service): while the service's daemon
        has it, what runs is what the terminal set up, and nothing is off
        that a person could turn on.

        Once for an entry: it is written down with the entry's name
        (`seen`), and an entry met again under that name changes nothing,
        so that what a person then chose in the menu stands, as it does
        once a service that was read is gone. An entry written again with
        other options has another name and is held for again. One that
        can't be opened has no name to know it by, and is held for at
        every start.

        Whether what there was to write down now was written."""
        if seen and seen == self._service_held_for:
            return True
        if self._settings_not_read:
            # Both are off already, and said to be. What the program had
            # kept can't be read and is not written over for this: it may
            # hold a person's own choices, which a later start can read,
            # and that start meets this entry as a new one.
            return True
        newly = [action for action in _SWITCHES if self._on[action]]
        for action in newly:
            self._on[action] = False
        if newly:
            logger.warning(
                "An autostart entry is there that this program can't read, so it runs without "
                "commands and without computer use until one is chosen in the menu"
            )
            with self._saying_of_a_service:
                self._off_for_service_not_read = True
            if self.keeper.keeping:
                # Met from the menu (Start at login), with a daemon of
                # this program's own running already: it is started again.
                self.keeper.stop()
                self.keeper.start()
            return True
        if self._off_for_service_not_read:
            # Turned off for it at an earlier look in this run, and still
            # to be said.
            return True
        # Both were off before the entry was met: a person turned them
        # off, and there is nothing to say. The entry is one that was met.
        self._service_held_for = seen or None
        return self._keep() is None

    def _keep_off_what_the_service_runs_without(self, without: frozenset[str]) -> bool:
        """A service set up for this address without commands or without
        computer use (`install --disable-shell`, or `install` in a shell
        that turned one off) runs without it. This program's daemon is for
        the same connection, and takes that service's place: it runs
        without it too, or a person who turned commands off for their
        service would have them back on by starting the app.

        Each such switch is held off here from now on, whatever the
        computer's own settings say of it: the service's option outranked
        a config file that turns commands on, and so does this program's
        (_daemon_command). While the service is there the menu greys the
        switch, since the service says it again at every start. Once it
        is gone the switch is the person's to turn on in the menu.

        Whether all of it is written down, which is what the service may
        be removed on: read back from the file, and written where the
        file doesn't say it, so that a write that failed at an earlier
        try is made again and never taken for done."""
        held = [
            action
            for action, (_name, _option, _entry, setting) in _SWITCHES.items()
            if setting in without
        ]
        newly = [action for action in held if self._on[action]]
        for action in newly:
            self._on[action] = False
            logger.info(
                "The autostart service runs without %s, and so does this program",
                _SWITCHES[action][2].lower(),
            )
        self._held_by_service = set(held)
        kept = self._written_down_as_off(held)
        if newly and self.keeper.keeping:
            # Asked for from the menu (Start at login), with a daemon of
            # this program's own running already: it is started again.
            self.keeper.stop()
            self.keeper.start()
        return kept

    def _written_down_as_off(self, actions: Sequence[Action]) -> bool:
        """Whether the program's settings file says off for each of
        `actions`, written now where it didn't."""

        def says_so() -> bool:
            saved = _saved(self.where)
            return saved is not None and all(
                saved.get(_SWITCHES[action][0]) is False for action in actions
            )

        if not actions or says_so():
            return True
        return self._keep() is None and says_so()

    def _let_go_of_what_a_service_that_is_gone_held(self) -> None:
        """Once a service's removal was tried: what it held off is this
        program's own, and the menu's to change, if the service is gone.
        By asking for its command again, and not by what the removal said
        of itself: a service that is still there says off at the next
        start whatever the menu showed meanwhile."""
        if not self._held_by_service:
            return
        try:
            there = self._service_arguments() is not None
        except (OSError, ValueError):
            there = True
        if not there:
            self._held_by_service = set()

    def _keep(self) -> OSError | None:
        """Write the two switches down, both each time: the file is
        replaced whole. What kept it from being written, if anything."""
        kept: dict[str, Any] = {
            name: self._on[switch] for switch, (name, *_rest) in _SWITCHES.items()
        }
        if self._service_held_for is not None:
            kept[SERVICE_SEEN] = self._service_held_for
        try:
            local_state.write_file(self.where / "tray.json", json.dumps(kept).encode("utf-8"))
        except OSError as exc:
            logger.warning("The switches' settings could not be saved: %s", exc)
            self._unsaved = True
            return exc
        self._unsaved = False
        return None

    def end(self) -> None:
        """Quit: the daemon and a command under way are stopped, and what
        was under way starts nothing more. A sign-out that was waiting for
        the daemon to stop doesn't go on to revoke the sign-in after this."""
        with self._commands:
            self._ended = True
            process = self._command_process
        if process is not None and process.poll() is None:
            process.terminate()
        self.keeper.stop(for_good=True)
        if self._unsaved:
            # A switch that could not be written down when it was chosen
            # (the person was told then) is tried once more: what kept the
            # file from being written may be gone, and a switch that was
            # turned off would otherwise be on at the next start.
            self._keep()
        with contextlib.suppress(OSError):
            (self.own / "status.json").unlink(missing_ok=True)
        if self._walk is not None:
            self._walk.end()

    # ── What the tray shows ──────────────────────────────────────────────

    def facts(self) -> Facts:
        updates = self.updates
        state = local_state.read(self.where, clock=self._clock)
        said = state is not None and (state.live or state.phase == local_state.STOPPED)
        signed_in = state.signed_in if state is not None and said else None
        if state is not None and state.live and state.signed_in:
            # A daemon that runs with a sign-in: one made since the menu's
            # sign-out, at a terminal say, which the menu didn't see.
            self._signed_out = False
        if self._signed_out or (state is not None and said and state.why == "signed_out"):
            signed_in = False
        walk = self._walk
        facts = Facts(
            state=state,
            now=self._clock(),
            keeping=self.keeper.keeping,
            paused=local_state.is_paused(self.where),
            signed_in=signed_in,
            computer_use=self._on[Action.COMPUTER_USE],
            start_at_login=self.shell.start_at_login(),
            doing=self._doing,
            update=ready.version if updates is not None and (ready := updates.ready) else None,
            computer_use_fixed=self._fixed_for(Action.COMPUTER_USE),
            commands=self._on[Action.COMMANDS],
            commands_fixed=self._fixed_for(Action.COMMANDS),
            # A person at the Mac's step is at a window of the program's.
            dialog_up=self._dialogs_up > 0 or (walk is not None and walk.attended()),
        )
        return facts if walk is None else walk.seen_in(facts)

    def _walk_pressed(self, name: str) -> None:
        """A button of the Mac's step was pressed: what it does shows at
        once, and not at the next tick."""
        walk = self._walk
        if walk is not None and not self._leaving:
            walk.pressed(name)
            walk.tick(self.facts())

    def tick(self) -> None:
        if self._leaving:
            return
        if local_state.stop_asked(self.own, os.getpid()):
            self.shell.quit()
            return
        facts = self.facts()
        walked: dict[str, Any] | None = None
        if self._walk is not None:
            # The step's window is opened, changed and taken away here,
            # and the menu and the icon say what it found by then.
            self._walk.tick(facts)
            facts = self._walk.seen_in(facts)
            walked = self._walk.said()
        self._tell_what_is_off_for_a_service(facts.state)
        view, asking = model.view(facts, self._manner), self._asking
        drawn = self._said
        if drawn is None or drawn[::2] != (view, asking) or not drawn[1]:
            # Shown again each second while the OS takes no icon.
            drawn = (view, self.shell.show(view), asking)
        # Written down when what there is to say changed, and again, with
        # nothing drawn again, for as long as the last write failed: `--quit`
        # finds the program by what is written.
        if drawn != self._said or walked != self._walked or not self._kept:
            self._walked = walked
            self._say(*drawn)
        if self.updates is not None:
            self.updates.tick()
            if self.updates.due(model.by_itself(facts)):
                # Nothing is using this computer, by what the daemon last
                # wrote: it is asked, and the version that waits goes in if
                # it says the same. Not where something began since the
                # facts were read: the version waits for the next look.
                self._begin(Doing.WORKING, self._update_if_idle)

    def _say(self, view: View | None, shown: bool, asking: Asked | None = None) -> None:
        """Keep what the tray shows in the program's own folder: how
        `--quit` finds the program, and how a check without a mouse reads
        the icon, the menu and a dialog that is up."""
        said: dict[str, Any] = {"pid": os.getpid(), "shown": shown}
        if self.updates is not None:
            said["version"] = self.updates.version
        if asking is not None:
            said["dialog"] = {
                "heading": asking.heading,
                "text": asking.text,
                "buttons": list(asking.buttons),
            }
        if self._walked is not None:
            said["step"] = self._walked
        if view is not None:
            self._said = (view, shown, asking)
            said.update(icon=view.icon.value, tooltip=view.tooltip)
            if view.attention:
                said["attention"] = True
            said["menu"] = [
                {"label": entry.label, "enabled": entry.enabled, "checked": entry.checked}
                for entry in view.menu
                if entry.label
            ]
        try:
            local_state.write_file(self.own / "status.json", json.dumps(said).encode("utf-8"))
        except OSError:
            self._kept = False
        else:
            self._kept = True

    # ── What a person chooses ────────────────────────────────────────────

    def choose(self, action: Action) -> None:
        if action is Action.QUIT:
            self.shell.quit()
        elif action is Action.OPEN_LOGS:
            self.logs.mkdir(parents=True, exist_ok=True)
            self.shell.open_folder(self.logs)
        elif action is Action.STEP:
            if self._walk is not None:
                self._walk.want()
        elif self._doing is None:
            question = None
            # Whether the update would stop a connection the program didn't
            # start, which is what the person is then asked, and whether
            # they were asked about cutting a chat's work off at all.
            stops_other = agreed = False
            # A switch asks nothing, off or on: both are on from the start,
            # which the first start's dialog says, and a person who turned
            # one off and chooses it again knows what it is.
            if action is Action.UPDATE:
                facts = self.facts()
                if model.other_connection(facts):
                    # A connection the program didn't start would be
                    # stopped: a person says so first, whatever it is doing.
                    question = (model.UPDATE_TITLE, model.UPDATE_OTHER_TEXT)
                    stops_other = agreed = True
                elif not model.idle(facts):
                    # A chat's work would be cut off: a person says so first.
                    question = (model.UPDATE_TITLE, model.UPDATE_TEXT)
                    agreed = True
            if question is not None and not self._confirm(*question):
                return
            works: dict[Action, Callable[[], None]] = {
                Action.UPDATE: functools.partial(self._update, stops_other, agreed),
                Action.SIGN_IN: self._sign_in,
                Action.SIGN_OUT: self._sign_out,
                Action.PAUSE: self._pause,
                Action.RESUME: self._resume,
                Action.CONNECT: self.keeper.start,
                Action.COMPUTER_USE: functools.partial(self._switch, Action.COMPUTER_USE),
                Action.COMMANDS: functools.partial(self._switch, Action.COMMANDS),
                Action.START_AT_LOGIN: self._switch_start_at_login,
            }
            # Not where something else was chosen while the question stood.
            self._begin(_DOING.get(action, Doing.WORKING), works[action])

    def _begin(self, doing: Doing, work: Callable[[], None]) -> bool:
        """Start `work` in a thread of its own, as what is under way, and
        say whether it was started: not while something else is.

        Looked at and said in one step. The menu and the version that goes
        in by itself are the drawing thread's, and the first start's
        sign-in is its dialog's thread's: each looked first and said
        afterwards, so two could start, a sign-in and an update that ends
        the program under it, and the first to finish said that nothing
        was under way.

        And nothing once the program is ending, for the updater or because
        it was quit: its window is asked to close and is not closed yet,
        and a pause chosen in that moment was kept for the program the
        updater starts. A version the updater did not take leaves the
        program as it was, and the menu with it."""
        with self._one_at_a_time:
            if self._doing is not None or self._leaving or self._ended:
                return False
            self._doing = doing
        self._in_a_thread(work)
        return True

    def _in_a_thread(self, work: Callable[[], None]) -> None:
        def run() -> None:
            try:
                work()
            except Exception:
                logger.exception("The tray program could not finish what was asked")
            finally:
                self._doing = None

        threading.Thread(target=run, name="tray-work", daemon=True).start()

    def _command(self, *command: str) -> int:
        """Run `autogpt-shim <command>` to its end, as the daemon is run,
        and return its exit code: 1 for one that quitting kept from
        starting."""
        with open_logs(self.logs) as (out, err):
            with self._commands:
                if self._ended:
                    return 1
                process = self._command_process = self._popen(
                    [*packaged.shim_command(), *self._arguments, *command],
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    creationflags=NO_WINDOW,
                )
                # Not handed to the OS as the daemon is (Shell.own): a
                # sign-in opens the person's browser, and a browser that
                # wasn't running would be this command's child, and end
                # with the tray program. Quit ends the command itself (end).
            try:
                return int(process.wait())
            finally:
                self._command_process = None

    def _sign_in(self) -> None:
        """As `autogpt-shim auth` does it: the browser opens on the
        platform's sign-in page, and the command waits for its answer."""
        failed = self._command("auth") != 0
        if self._walk is not None:
            # A Mac's first window, where it is still up, says where the
            # sign-in stands.
            self._walk.signed_in(not failed)
        if failed:
            self._tell(SIGN_IN_FAILED)
        if not failed:
            self._signed_out = False
            self.keeper.start()

    def _sign_out(self) -> None:
        self.keeper.stop()
        if self._command("revoke") == 0:
            self._signed_out = True
        elif not self._ended:
            self._show(SIGN_OUT_FAILED)
            self.keeper.start()

    def _pause(self) -> None:
        local_state.pause(self.where)

    def _resume(self) -> None:
        local_state.resume(self.where)
        self.keeper.start()

    def _switch(self, action: Action) -> None:
        """Turn computer use or commands off, or on again. The daemon
        takes the setting when it starts, so it is started again with it.

        Not one that something fixes (_in_the_menu): the menu greys it,
        and a choice that got here all the same changes nothing."""
        if not self._in_the_menu(action):
            return
        self._on[action] = not self._on[action]
        entry = _SWITCHES[action][2].lower()
        saved = self._keep() is None
        if self.keeper.keeping:
            self.keeper.stop()
            self.keeper.start()
        if not saved:
            # Said once the daemon runs as chosen, and not before: turned
            # off, it must be off now, whatever was kept, and a dialog
            # waits for its button.
            self._show(SETTING_NOT_SAVED.format(entry))

    def _update(self, stops_other: bool = False, agreed: bool = False) -> None:
        """Put the version that is ready in place, as a person chose in the
        menu. The daemon is stopped as quitting stops it, the updater is
        handed the package, and the program ends: the updater waits for
        that, swaps the program's folder and starts the program again with
        the options this one was started with. Signed in, paused, starting
        at login: each is kept outside the program's folder, and is as it
        was.

        A person who was asked about cutting a chat's work off said yes to
        it (`agreed`). One who was not asked chose while nothing was using
        this computer, by what the daemon had written, which is a moment
        old: a chat's request that began since would be cut off with
        nobody asked. So the daemon the program keeps is then asked to
        stop if nothing is using the computer, as for a version that goes
        in by itself, and where it does not say yes, the person is asked
        after all (_stops_unasked).

        A daemon the program didn't start is asked to stop as well, where
        the person agreed to that (`stops_other`), and waited for: the
        updater would end it with no word, where it runs from the
        program's folder. The program starts its own afterwards, as after
        any update. One that nobody was asked about stays, and the version
        waits.

        Where the updater doesn't take it, the daemon is started again and
        the program goes on as the version it is. A person chose this, so
        each way it can come to nothing is said in a dialog: the menu
        would only go back to offering the update. (A version that goes in
        by itself says nothing: nobody asked for it.)

        Not while the program is looking for a newer version, which can
        take as long as a download: asked first, without waiting, and with
        a look under way nothing is stopped and the version waits
        (Updates.no_look_meanwhile). From then on no look starts until the
        version was handed over, or was not."""
        ready = self.updates
        if ready is None or ready.ready is None:
            return
        with ready.no_look_meanwhile() as free:
            if not free:
                ready.put_off_for_a_look()
                self._show(UPDATE_AFTER_A_LOOK)
                return
            kept = self.keeper.keeping
            if kept and not agreed and not self._stops_unasked():
                if self._ended or not self._confirm(model.UPDATE_TITLE, model.UPDATE_UNSURE_TEXT):
                    # Nothing was stopped, and the menu still offers it.
                    return
            self.keeper.stop()
            other = None if kept else local_state.read(self.where, clock=self._clock)
            if other is not None and other.live:
                if not stops_other or not self._stop_the_other(other.pid):
                    logger.warning(
                        "A connection that was started outside this app is running, so "
                        "version %s is not put in place",
                        ready.ready.version,
                    )
                    ready.put_off(updates.ASK_AGAIN_SECONDS)
                    if not self._ended:
                        # Asked to stop, it did not; or it came up since the
                        # update was chosen, and nobody was asked about it.
                        self._show(UPDATE_OTHER_STAYS if stops_other else UPDATE_NOT_INSTALLED)
                    return
                kept = True
            if not self._hand_over(ready, kept) and not self._ended:
                # The connection is back by now, where there was one.
                self._show(UPDATE_NOT_INSTALLED)

    def _stops_unasked(self) -> bool:
        """Whether the daemon the program keeps may be stopped for a
        version a person chose, with nobody asked about a chat's work: it
        stopped because nothing was using this computer, by its own word
        (Keeper.stop_if_idle), or none runs (between two runs).

        By nothing else. One that says no is in use, or was a moment ago.
        One that can't be asked, or gives no answer, is not known to be
        idle: what it last wrote of itself is a moment old, also where
        that says it is paused or connecting, and a daemon that is
        connecting again can have taken a chat's request since."""
        return self.keeper.stop_if_idle(model.HELD_SECONDS) or not self.keeper.runs

    def _update_if_idle(self) -> None:
        """Put the version that is ready in place if nothing is using this
        computer, with nobody asked: the daemon says whether anything is,
        and stops only if nothing is (Keeper.stop_if_idle). One that says
        no runs on, and is asked again after ASK_AGAIN_SECONDS. With no
        daemon running there is nothing to ask and nothing to cut off.

        The daemon is not asked while the program is looking for a newer
        version: it would stop, and the version would then wait behind the
        look with this computer disconnected. Asked first, without waiting
        (Updates.no_look_meanwhile), and tried again after
        ASK_AGAIN_SECONDS as well."""
        ready = self.updates
        if ready is None or ready.ready is None:
            return
        with ready.no_look_meanwhile() as free:
            if not free:
                ready.put_off_for_a_look()
                return
            kept = self.keeper.keeping
            if kept:
                if not self.keeper.stop_if_idle(model.HELD_SECONDS):
                    logger.info(
                        "Version %s waits: the daemon did not stop when asked to if nothing "
                        "is using this computer",
                        ready.ready.version,
                    )
                    ready.put_off(updates.ASK_AGAIN_SECONDS)
                    return
                logger.info(
                    "The daemon stopped for version %s: nothing is using this computer",
                    ready.ready.version,
                )
            if not kept and model.other_connection(self.facts()):
                # One that something else started came up meanwhile.
                return
            with self._one_at_a_time:
                self._doing = Doing.UPDATING
            self._hand_over(ready, kept)

    def _hand_over(self, ready: Updates, kept: bool) -> bool:
        """Hand the version to the updater and end, with the daemon
        stopped: whether the updater took it. `kept` when there was a
        connection before: it is started again where nothing was handed
        over."""
        if self._ended:
            return False
        if ready.put_in_place(self._arguments):
            self._leaving = True
            self.shell.quit()
            return True
        if kept:
            self.keeper.start()
        return False

    def _stop_the_other(self, pid: int) -> bool:
        """Ask a daemon the program didn't start to stop, as its service
        manager's signal would, and wait until its process has gone:
        whether it has, by STOP_SECONDS."""
        try:
            local_state.ask_to_stop(self.where, pid)
        except OSError as exc:
            logger.warning("The connection could not be asked to stop: %s", exc)
            return False
        give_up = time.monotonic() + STOP_SECONDS
        while local_state.process_runs(pid):
            if time.monotonic() >= give_up or self._ended:
                return False
            time.sleep(0.05)
        return True

    def _set_start_at_login(self, on: bool) -> str | None:
        """Have the OS's tray set it. Where it couldn't, the answer is what
        to tell the person, who would otherwise take it for done."""
        try:
            self.shell.set_start_at_login(on)
        except CantStartAtLogin as exc:
            logger.warning("The tray program can't start at login: %s", exc)
            return str(exc)
        except OSError as exc:
            logger.warning("Whether the tray program starts at login could not be set: %s", exc)
            return START_AT_LOGIN_FAILED
        return None

    def _tell(self, text: str | None) -> None:
        if text is not None and not self._ended:
            self._show(text)

    def _switch_start_at_login(self) -> None:
        if self.shell.start_at_login():
            self._tell(self._set_start_at_login(False))
        else:
            # What starts at login is the tray program, which runs the
            # daemon, and no longer the daemon alone.
            self._tell(self._take_the_services_place(at_login=True))


def read_command(arguments: Sequence[str]) -> tuple[Path, frozenset[str]] | None:
    """What a start of `autogpt-shim` with `arguments` (its options, then
    its command) comes to, by the command line's own reading of them: the
    state folder of the AutoGPT address it connects to, which is the
    folder a daemon started so would use, and which of commands and
    computer use it runs without, by the settings' names (what its options
    turn off, `--disable-shell`, or the config file it names does). None
    where they can't be read.

    None as well where the address hangs on this process's environment. A
    service is started by the account's login, not from here: a variable
    set only in the shell this program was started from (the address of a
    preview, say) is not in the service's environment, and read with it a
    service for the hosted platform looked like one for that preview. What
    it runs without is read without this environment for the same reason.

    Both from one reading. Read apart, the second reading could fail where
    the first had not, and "can't tell" was then no different from "turns
    nothing off"."""
    from .. import cli

    try:
        options = cli._build_parser().parse_args(arguments)
        as_started = cli._build_config(options, environment=False)
        where = local_state.folder(cli._build_config(options))
        if where != local_state.folder(as_started):
            logger.warning("A command's address hangs on this program's own environment")
            return None
    except (SystemExit, Exception) as exc:
        # argparse ends the program for options it can't read.
        logger.warning("A command could not be worked out: %s", type(exc).__name__)
        return None
    settings = (setting for _name, _option, _entry, setting in _SWITCHES.values())
    return where, frozenset(setting for setting in settings if not getattr(as_started, setting))


def where_of(arguments: Sequence[str]) -> Path | None:
    """The state folder of the AutoGPT address that `autogpt-shim` connects
    to when it is started with `arguments`, or None where that can't be
    told (read_command)."""
    read = read_command(arguments)
    return None if read is None else read[0]


def started_without(arguments: Sequence[str]) -> frozenset[str] | None:
    """Which of commands and computer use an `autogpt-shim` started with
    `arguments` runs without, by the settings' names. None where the
    command can't be read, which is not the same as none of them: a
    service that can't be read is nobody's to replace."""
    read = read_command(arguments)
    return None if read is None else read[1]


def _saved(where: Path) -> dict[str, Any] | None:
    """The tray program's settings for the deployment whose state is in
    `where`: none ({}) where it has kept none yet, and None where it has
    kept some and they can't be read.

    The two are not the same. A computer has computer use and commands on
    unless a person turned one off, so with nothing kept both are on. With
    something kept that can't be read (the file is another program's to
    read just now, its permissions changed, it holds something else), the
    person may have turned one off, and taking that for "nothing kept"
    turned it back on without a word. A file that can't be opened is
    tried a few times first: on Windows one that another program has open
    this moment can be read the next."""
    path = where / "tray.json"
    for attempt in range(SAVED_TRIES):
        try:
            held = path.read_bytes()
        except FileNotFoundError:
            return {}
        except OSError as exc:
            if attempt + 1 < SAVED_TRIES:
                time.sleep(SAVED_PAUSE_SECONDS)
                continue
            logger.warning("The program's own settings can't be read: %s", exc)
            return None
        try:
            saved = json.loads(held)
        except ValueError as exc:
            logger.warning("The program's own settings are not what it wrote: %s", exc)
            return None
        if not isinstance(saved, dict):
            logger.warning("The program's own settings are not what it wrote")
            return None
        return saved
    return None


def _kept_on(saved: dict[str, Any] | None, name: str) -> bool:
    """Whether the switch kept as `name` is on, by what was kept (_saved).

    On where nothing was kept of it: a computer has both on unless a
    person turned one off, and settings from before there was a switch
    for commands say nothing of them. As it was kept, where that is a
    plain yes or no. And off where what was kept can't be read, all of it
    or this one: it may be a no."""
    if saved is None:
        return False
    return saved[name] is True if name in saved else True


def _fixed(config: Any, setting: str) -> bool | None:
    """What the config file or the environment says of `setting`, or None
    where neither names it. The tray program gives the settings it loads
    nothing of its own for these two, so one that was set at all was set
    there, and a daemon the program starts reads the same."""
    return getattr(config, setting) if setting in config.model_fields_set else None


def _set_large_logs_aside(logs: Path) -> None:
    """Keep the daemon's logs from growing for good: one past LOG_BYTES
    becomes `<name>.1`, in place of the one before it."""
    for log in (install.default_stdout_log().name, install.default_stderr_log().name):
        with contextlib.suppress(OSError):
            if (logs / log).stat().st_size > LOG_BYTES:
                os.replace(logs / log, logs / f"{log}.1")


def main(argv: Sequence[str] | None = None) -> int:
    """The tray program. It takes the options that say which platform and
    which config file, as `autogpt-shim` does, and hands them on to it."""
    parser = argparse.ArgumentParser(
        prog=packaged.TRAY_NAME,
        description="Show this computer's connection to AutoGPT in the tray, and run it from there.",
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--platform-url", default=None)
    parser.add_argument("--platform-oauth-url", default=None)
    parser.add_argument(
        "--quit", action="store_true", help="Ask the tray program that is running to quit."
    )
    # What a Mac's updater starts the app with, after its own options: it
    # has no other way to say that it started it (updates.RESTARTED_OPTION).
    parser.add_argument(
        updates.RESTARTED_OPTION, dest="after_update", action="store_true", help=argparse.SUPPRESS
    )
    given = sys.argv[1:] if argv is None else list(argv)
    # Setup and the updater start the program for a moment's work of their
    # own, which is done before anything of the tray's start.
    answered = hooks.answer(given)
    if answered is not None:
        return answered
    args = parser.parse_args(given)
    own = local_state.own_folder() / "tray"
    # One tray program for an account: held until this process ends.
    lock, free = local_state.take_lock(own / "lock")
    if args.quit:
        return _quit_the_one_that_runs(own, free)
    if not free:
        return 0
    packaged.restore_environment_for_children()
    logs = install.default_stdout_log().parent
    logs.mkdir(parents=True, exist_ok=True)
    _set_large_logs_aside(logs)
    logging.basicConfig(
        filename=logs / "tray.log",
        encoding="utf-8",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    arguments: list[str] = []
    overrides: dict[str, Any] = {}
    config_file: Path | None = None
    if args.config is not None:
        # Absolute, as the service's is: the entry that starts the program
        # at login keeps these options, and a login starts it elsewhere.
        config_file = Path(install._absolute_as_given(args.config.expanduser()))
        arguments += ["--config", str(config_file)]
    for option in ("platform_url", "platform_oauth_url"):
        if getattr(args, option) is not None:
            arguments += ["--" + option.replace("_", "-"), getattr(args, option)]
            overrides[option] = getattr(args, option)
    shell = _shell(arguments)
    if shell is None:
        print(
            "The tray program is for Windows and macOS so far, and on macOS it needs the "
            "frameworks the standalone download and the computer-use extra come with. On this "
            "computer, run `autogpt-shim start`.",
            file=sys.stderr,
        )
        return 1
    try:
        config = load_config(config_path=config_file, overrides=overrides)
    except (ValidationError, ConfigFileError) as exc:
        logger.error("The configuration could not be loaded: %s", exc)
        shell.tell(model.NAME, local_state.WHY["setting"])
        return 78
    if config.session_id and config.session_id.strip():
        # `autogpt-shim start` would connect one chat's session, which says
        # nothing of itself here and looks for no pause and no stop: the
        # tray would show a computer that isn't connected, and its Pause
        # would do nothing.
        logger.error(
            "This configuration names one chat's session (session_id), which the tray "
            "program can neither show nor pause. Run it with `autogpt-shim start`, or "
            "leave session_id out for the connection the tray program keeps."
        )
        shell.tell(model.NAME, local_state.WHY["setting"])
        return 78
    restarted = hooks.take_restarted() or args.after_update
    keeps_up_to_date = updates.installed(config.update_source)
    where = local_state.folder(config)
    # This program has started no daemon yet: one that runs for this
    # computer's connection is one that something else started.
    running = local_state.read(where)
    if keeps_up_to_date is not None and keeps_up_to_date.begin(
        arguments, restarted=restarted, daemon_runs=running is not None and running.live
    ):
        # A version fetched earlier is being put in place: the updater
        # waits for this program to end, and starts the new one.
        return 0
    first_start = hooks.take_first_start(own)
    greeted = None
    if shell.manner is model.Manner.MAC:
        # A Mac's app has no installer's note to go by: a start is the
        # first for as long as the window that says the app is here was
        # not answered on this account, which the app notes once it was.
        first_start = first_start or not hooks.started_before(own)
        greeted = functools.partial(hooks.note_started, own)
    hooks.remember(own, config)
    tray = Tray(
        shell,
        arguments,
        where,
        own=own,
        logs=logs,
        updates=keeps_up_to_date,
        first_start=first_start,
        greeted=greeted,
        computer_use_fixed=_fixed(config, "enable_computer_use"),
        commands_fixed=_fixed(config, "enable_shell"),
        # The step proves computer use with the driver the connection uses.
        looks={"driver": config.cua_driver_path},
    )
    try:
        tray.begin()
        shell.run(tray.tick, tray.choose)
    except Exception:
        # Logged, and not left to end a windowed program in a dialog that
        # shows a person a traceback.
        logger.exception("The tray program stopped unexpectedly")
        return 1
    finally:
        tray.end()
        del lock
    return 0


def _shell(arguments: Sequence[str]) -> Shell | None:
    """This OS's tray, where there is one yet. It is told the program's
    options, for the entry that starts the program at login."""
    if sys.platform == "win32":
        from .windows import WindowsShell

        return WindowsShell(arguments)
    if sys.platform == "darwin":
        from . import macos

        # Drawn with AppKit, which an install of the package alone on a
        # Python (no computer-use extra) doesn't have.
        return macos.MacShell(arguments) if macos.has_appkit() else None
    return None


def _quit_the_one_that_runs(own: Path, free: bool) -> int:
    """`--quit`: ask the tray program that runs to quit, and wait until it
    has. 0 once none runs."""
    if free:
        return 0
    try:
        pid = int(json.loads((own / "status.json").read_bytes())["pid"])
    except (OSError, ValueError, TypeError, KeyError):
        return 1
    local_state.ask_to_stop(own, pid)
    give_up = time.monotonic() + QUIT_SECONDS
    while time.monotonic() < give_up:
        lock, free = local_state.take_lock(own / "lock")
        if free:
            if lock is not None:
                lock.close()
            return 0
        time.sleep(0.2)
    return 1


__all__ = ["CantStartAtLogin", "Keeper", "Shell", "Tray", "main"]
