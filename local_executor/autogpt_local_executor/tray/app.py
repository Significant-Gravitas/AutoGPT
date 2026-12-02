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
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from .. import install, local_state, packaged, supervise
from ..config import ConfigFileError, load_config
from . import model
from .model import Action, Doing, Facts, View

logger = logging.getLogger(__name__)

# How long the daemon gets to stop once it is asked, before it is ended,
# and how often it is asked meanwhile.
STOP_SECONDS = 10.0
STOP_AGAIN_SECONDS = 1.0
# How long `--quit` waits for the tray program that runs to be gone.
QUIT_SECONDS = 30.0
# Past this size a log is set aside, once, when the tray program starts.
LOG_BYTES = 5 * 1024 * 1024
# No console window for anything the tray program starts (Windows).
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# What turning computer use on allows, in docs/COMPUTER_USE.md's words.
COMPUTER_USE_TITLE = "Turn on computer use?"
COMPUTER_USE_TEXT = (
    "With computer use, Otto operates apps on this computer: it reads windows, clicks, "
    "types, fills forms, runs menus and drives Chromium pages. It works mostly in the "
    "background, so the window you are using keeps focus.\n\n"
    "Turn it on for this computer?"
)
SIGN_IN_FAILED = "The sign-in didn't finish. Choose Sign in to try again."
SETTING_NOT_SAVED = (
    "The computer use setting couldn't be saved. It is as you set it now, and may be as it "
    "was before the next time AutoGPT starts."
)
SIGN_OUT_FAILED = "Couldn't sign out. Check the connection to AutoGPT, then try again."
START_AT_LOGIN_FAILED = "Couldn't change whether AutoGPT starts at login."

_DOING = {Action.SIGN_IN: Doing.SIGNING_IN, Action.SIGN_OUT: Doing.SIGNING_OUT}


class CantStartAtLogin(Exception):
    """Why an OS's tray can't have the program start at login, in words
    for the person who asked for it."""


class Shell(Protocol):
    """What an OS's tray does for the program."""

    def show(self, view: View) -> bool:
        """Draw the icon, its tooltip and the menu. False while the OS has
        nowhere to put an icon (no taskbar yet): it is shown again later."""

    def confirm(self, title: str, text: str) -> bool:
        """Ask a yes-or-no question in a plain dialog."""

    def tell(self, title: str, text: str) -> None: ...

    def open_folder(self, folder: Path) -> None: ...

    def start_at_login(self) -> bool | None:
        """Whether the tray program starts at login; None where it can't
        be set."""

    def why_not_at_login(self) -> str | None:
        """Why the program, as it was started, could not be set to start
        at login, in words for a person; None when it could. Nothing is
        changed by asking."""

    def set_start_at_login(self, on: bool) -> None:
        """CantStartAtLogin where it can't be turned on for a reason a
        person can do something about, and OSError where the OS refused."""

    def own(self, pid: int) -> None:
        """Have the OS end process `pid`, and what it started, when the
        tray program ends, however it ends."""

    def leave_running(self, pid: int) -> None:
        """Take that back for what process `pid`, which has ended, left
        running: it runs on, also after the tray program."""

    def end_what_it_started(self, pid: int) -> None:
        """End now what process `pid`, which has ended, left running."""

    def run(self, tick: Callable[[], None], chosen: Callable[[Action], None]) -> None:
        """Run until quit: `tick` about once a second, and `chosen` with
        the action of a menu entry a person picked."""

    def quit(self) -> None: ...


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
        # leave_running, end_what_it_started); none where a test keeps a
        # daemon with no OS behind it.
        self._shell = shell
        self._starting = threading.Lock()
        self._closed = False
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._process: Any = None
        # The daemon that didn't stop when it was asked and was ended, if
        # the one that runs is such a one: it stopped nothing it had started.
        self._had_to_end: Any = None

    @property
    def keeping(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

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
            self._end(self._process)
            if self._thread is not None:
                self._thread.join()
            self._thread = None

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
            try:
                try:
                    if self._shell is not None:
                        self._shell.own(process.pid)
                except OSError as exc:
                    logger.warning("The daemon may outlive the tray program: %s", exc)
                if stop.is_set():
                    # Asked while the process was being made.
                    self._end(process)
                return int(process.wait())
            finally:
                self._process = None
                self._settle(process)

    def _settle(self, process: Any) -> None:
        """What becomes of what a daemon that has ended left running, which
        the OS would end with the tray program (Shell.own).

        One that stopped by itself stopped what it had under way. What is
        still running, it left running on purpose (an app that computer
        use opened for a person, a program a command started to outlive
        it), as a daemon under a service manager does: it runs on from
        here, whatever becomes of the tray program. Quitting the tray
        program, or an update of it, must not close a person's document.

        One that had to be ended stopped nothing, and nothing else will:
        what it started is ended with it.

        Each daemon's by how that daemon ended. Kept for the tray
        program's end, one daemon that had to be ended decided for every
        later one too, and what those had opened was closed at Quit."""
        if self._shell is None:
            return
        had_to_end, self._had_to_end = self._had_to_end is process, None
        try:
            if had_to_end:
                self._shell.end_what_it_started(process.pid)
            else:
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
                    if process.poll() is None:
                        self._had_to_end = process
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
        clock: Callable[[], float] = time.time,
        computer_use_required: bool = False,
    ) -> None:
        self.shell = shell
        # The daemon's state folder, and the tray program's own.
        self.where, self.own, self.logs = where, own, logs
        self._arguments = list(arguments)
        self._popen = popen
        self._remove_service = remove_service
        self._service_arguments = service_arguments
        self._clock = clock
        # The program's own setting, kept beside the daemon's state: the
        # daemon is started with computer use when it is on.
        self._with_computer_use = _saved(where).get("computer_use") is True
        # On in the settings the daemon reads for itself (a config file, the
        # environment): leaving the option out when starting it turns
        # nothing off, so the menu doesn't offer to.
        self._computer_use_required = computer_use_required
        # Signed out from the menu: the daemon's last word predates that.
        self._signed_out = False
        self._doing: Doing | None = Doing.STARTING
        self._ended = False
        # Held while a command is started, and while quitting looks for one.
        self._commands = threading.Lock()
        self._command_process: Any = None
        self._said: tuple[View, bool] | None = None
        # Whether what the tray shows was written down the last time.
        self._kept = False
        self.keeper = Keeper(self._daemon_command, where, logs, popen=popen, shell=shell)

    def _daemon_command(self) -> list[str]:
        setting = ["--enable-computer-use"] if self._with_computer_use else []
        return supervise.daemon_command([*self._arguments, "start", *setting])

    def begin(self) -> None:
        self._say(None, False)
        self._in_a_thread(self._start)

    def _start(self) -> None:
        not_at_login = self._take_the_services_place()
        self.keeper.start()
        # Said once the daemon is starting: a dialog waits for its button.
        self._tell(not_at_login)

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
        connection at login, and this program shows its daemon."""
        cant = self.shell.why_not_at_login()
        if cant is not None:
            logger.warning("Any autostart service is left in place: %s", cant)
            return cant if at_login else None
        if not self._the_service_is_for_this_address():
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
        if at_login or (done is not None and done.service.found):
            return self._set_start_at_login(True)
        return None

    def _the_service_is_for_this_address(self) -> bool:
        """Whether the autostart service, if there is one, connects to the
        AutoGPT this program is for. Also true where there is no service:
        nothing of another address is there to leave alone. False where its
        command can't be read, or names an address that can't be worked
        out: what can't be told to be this program's own stays."""
        try:
            arguments = self._service_arguments()
        except (OSError, ValueError) as exc:
            logger.warning("The autostart service's command could not be read: %s", exc)
            return False
        if arguments is None:
            return True
        theirs = where_of(arguments)
        if theirs != self.where:
            logger.info(
                "The autostart service is for another AutoGPT address, and is left in place"
                if theirs is not None
                else "The autostart service's address could not be worked out; it is left in place"
            )
            return False
        return True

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
        with contextlib.suppress(OSError):
            (self.own / "status.json").unlink(missing_ok=True)

    # ── What the tray shows ──────────────────────────────────────────────

    def facts(self) -> Facts:
        state = local_state.read(self.where, clock=self._clock)
        said = state is not None and (state.live or state.phase == local_state.STOPPED)
        signed_in = state.signed_in if state is not None and said else None
        if state is not None and state.live and state.signed_in:
            # A daemon that runs with a sign-in: one made since the menu's
            # sign-out, at a terminal say, which the menu didn't see.
            self._signed_out = False
        if self._signed_out or (state is not None and said and state.why == "signed_out"):
            signed_in = False
        return Facts(
            state=state,
            now=self._clock(),
            keeping=self.keeper.keeping,
            paused=local_state.is_paused(self.where),
            signed_in=signed_in,
            computer_use=self._with_computer_use,
            start_at_login=self.shell.start_at_login(),
            doing=self._doing,
            computer_use_required=self._computer_use_required,
        )

    def tick(self) -> None:
        if local_state.stop_asked(self.own, os.getpid()):
            self.shell.quit()
            return
        view = model.view(self.facts())
        drawn = self._said
        if drawn is None or drawn[0] != view or not drawn[1]:
            # Shown again each second while the OS takes no icon.
            drawn = (view, self.shell.show(view))
        # Written down when what there is to say changed, and again, with
        # nothing drawn again, for as long as the last write failed: `--quit`
        # finds the program by what is written.
        if drawn != self._said or not self._kept:
            self._say(*drawn)

    def _say(self, view: View | None, shown: bool) -> None:
        """Keep what the tray shows in the program's own folder: how
        `--quit` finds the program, and how a check without a mouse reads
        the icon and the menu."""
        said: dict[str, Any] = {"pid": os.getpid(), "shown": shown}
        if view is not None:
            self._said = (view, shown)
            said.update(icon=view.icon.value, tooltip=view.tooltip)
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
        elif self._doing is None:
            turning_on = action is Action.COMPUTER_USE and not self._with_computer_use
            # Asked once, before it is turned on, and not when it is turned off.
            if turning_on and not self.shell.confirm(COMPUTER_USE_TITLE, COMPUTER_USE_TEXT):
                return
            if self._doing is not None:
                # Something else was chosen while the question stood.
                return
            work = {
                Action.SIGN_IN: self._sign_in,
                Action.SIGN_OUT: self._sign_out,
                Action.PAUSE: self._pause,
                Action.RESUME: self._resume,
                Action.CONNECT: self.keeper.start,
                Action.COMPUTER_USE: self._switch_computer_use,
                Action.START_AT_LOGIN: self._switch_start_at_login,
            }[action]
            self._doing = _DOING.get(action, Doing.WORKING)
            self._in_a_thread(work)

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
        if failed and not self._ended:
            self.shell.tell(model.NAME, SIGN_IN_FAILED)
        if not failed:
            self._signed_out = False
            self.keeper.start()

    def _sign_out(self) -> None:
        self.keeper.stop()
        if self._command("revoke") == 0:
            self._signed_out = True
        elif not self._ended:
            self.shell.tell(model.NAME, SIGN_OUT_FAILED)
            self.keeper.start()

    def _pause(self) -> None:
        local_state.pause(self.where)

    def _resume(self) -> None:
        local_state.resume(self.where)
        self.keeper.start()

    def _switch_computer_use(self) -> None:
        """The daemon takes the setting when it starts, so it is started
        again with it."""
        self._with_computer_use = not self._with_computer_use
        settings = json.dumps({"computer_use": self._with_computer_use}).encode("utf-8")
        saved = True
        try:
            local_state.write_file(self.where / "tray.json", settings)
        except OSError as exc:
            logger.warning("The computer use setting could not be saved: %s", exc)
            saved = False
        if self.keeper.keeping:
            self.keeper.stop()
            self.keeper.start()
        if not saved:
            # Said once the daemon runs as chosen, and not before: turned
            # off, computer use must be off now, whatever was kept, and a
            # dialog waits for its button.
            self.shell.tell(model.NAME, SETTING_NOT_SAVED)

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
            self.shell.tell(model.NAME, text)

    def _switch_start_at_login(self) -> None:
        if self.shell.start_at_login():
            self._tell(self._set_start_at_login(False))
        else:
            # What starts at login is the tray program, which runs the
            # daemon, and no longer the daemon alone.
            self._tell(self._take_the_services_place(at_login=True))


def where_of(arguments: Sequence[str]) -> Path | None:
    """The state folder of the AutoGPT address that `autogpt-shim` connects
    to when it is started with `arguments` (its options, then its command):
    by the command line's own reading of them, so that it is the folder a
    daemon started so would use. None where they can't be read.

    None as well where the answer hangs on this process's environment. A
    service is started by the account's login, not from here: a variable
    set only in the shell this program was started from (the address of a
    preview, say) is not in the service's environment, and read with it a
    service for the hosted platform looked like one for that preview."""
    from .. import cli

    try:
        options = cli._build_parser().parse_args(arguments)
        where = local_state.folder(cli._build_config(options))
        if where != local_state.folder(cli._build_config(options, environment=False)):
            logger.warning("A command's address hangs on this program's own environment")
            return None
        return where
    except (SystemExit, Exception) as exc:
        # argparse ends the program for options it can't read.
        logger.warning("A command's address could not be worked out: %s", type(exc).__name__)
        return None


def _saved(where: Path) -> dict[str, Any]:
    """The tray program's settings for the deployment whose state is in
    `where`, or none."""
    try:
        saved = json.loads((where / "tray.json").read_bytes())
    except (OSError, ValueError):
        return {}
    return saved if isinstance(saved, dict) else {}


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
    args = parser.parse_args(argv)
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
            "The tray program is for Windows so far. On this computer, run `autogpt-shim start`.",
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
    tray = Tray(
        shell,
        arguments,
        local_state.folder(config),
        own=own,
        logs=logs,
        computer_use_required=config.enable_computer_use,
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
