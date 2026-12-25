"""A computer of stand-ins for `autogpt-shim connect` to run on.

Its files are real, under a home folder of the test's own. Its service
manager, its daemons, its keychain and its browser are stand-ins, and they
keep apart what `connect` once took for one thing:

- what an entry's **file** says, which is what a login would start;
- what the service manager has **read or loaded** of it, which is what it
  starts when it is told to now: systemd goes by the unit as it last read
  it, launchd by the job as it was loaded;
- what **runs**: a daemon for one AutoGPT, as one process, which says of
  itself what it was started as.

So a test can put a computer in the states a retry meets: the file
written and never read, a config file changed under a running service, a
job that could not be unloaded, a daemon that ended while the person
signed in. `Systemd` and `Launchd` answer as `systemctl --user` and
`launchctl` do, and write down what they were asked.
"""

from __future__ import annotations

import plistlib
import shlex
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from autogpt_local_executor import connect, install, local_state
from autogpt_local_executor.config import HOSTED_PLATFORM_URL, ShimConfig

UNIT = "autogpt-shim.service"
LABEL = "co.agpt.shim"
# The label an earlier version's LaunchAgent had, which only `install`
# spells (tests/test_packaging.py).
FORMER_LABEL = install.FORMER_LAUNCHD_LABEL
UID = 501
PROGRAM = "/opt/autogpt/bin/autogpt-shim"
ADDRESS = "https://platform.example.com/auth/authorize?client_id=autogpt-local-executor"
PORT = 41899
BACKEND = "https://backend.example.com"
SIGN_IN_PAGES = "https://app.example.com/auth"
# The process of a daemon somebody started in a terminal.
BY_HAND = 7001


def result(code: int | None, text: str = "", failure: str | None = None) -> Any:
    return install.CommandResult(code, text, failure)


# The two words after `start` that turn something off, and the setting
# each turns off.
_TURNS_OFF = {"--disable-shell": "enable_shell", "--disable-computer-use": "enable_computer_use"}


class Clock:
    """The time of day and the time that only goes forward, as one number
    the test moves: a wait here takes no time."""

    def __init__(self) -> None:
        self.now = 1_700_000_000.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class Daemon:
    """One AutoGPT's daemon on the computer: the process that runs it, and
    what it says of itself in its state file. A start is what `comes_to`
    says of it: where the daemon is, by how long after the start."""

    def __init__(self, clock: Clock, address: str) -> None:
        self.address = address
        self._clock = clock
        self.starts = 0
        # What its file held before any start in this test.
        self.before: local_state.State | None = None
        # For each start in turn (the last one for every later start): what
        # the daemon says, and from how many seconds after the start.
        self.comes_to: list[list[tuple[float, str, str | None]]] = [
            [(0.0, local_state.STARTING, None), (1.0, local_state.CONNECTED, None)]
        ]
        # The process that runs it, what it says it was started as, and
        # the sign-in it says it uses.
        self.pid: int | None = None
        self.started_as: str | None = None
        self.signs_in_as: str | None = None
        # Whether it says commands and computer use are on for this run
        # of it.
        self.commands, self.computer_use = True, False
        self._started_at: float | None = None
        # When it was told to stop, and the reason its last word gives.
        self._ended: tuple[float, str] | None = None

    def state(self, phase: str, why: str | None = None, *, at: float | None = None) -> Any:
        return local_state.State(
            phase=phase,
            since=self._clock.now,
            why=why,
            signed_in=None,
            computer_use=self.computer_use,
            busy=False,
            last_work_at=None,
            pid=self.pid or 4242,
            written_at=self._clock.now if at is None else at,
            live=phase != local_state.STOPPED,
            started_as=self.started_as,
            signs_in_as=self.signs_in_as,
            commands=self.commands,
        )

    def start(
        self,
        pid: int,
        started_as: str | None,
        signs_in_as: str | None = None,
        *,
        commands: bool = True,
        computer_use: bool = False,
    ) -> None:
        self.starts += 1
        self.pid, self.started_as, self.signs_in_as = pid, started_as, signs_in_as
        self.commands, self.computer_use = commands, computer_use
        self._started_at, self._ended = self._clock.now, None

    def by_hand(
        self,
        signs_in_as: str | None = None,
        *,
        commands: bool = True,
        computer_use: bool = False,
    ) -> None:
        """Started by somebody in a terminal, and connected. `signs_in_as`
        is the sign-in it says it uses: none, as a version from before a
        daemon said one. `commands` and `computer_use` are what it says
        it has on."""
        self.comes_to = [[(0.0, local_state.CONNECTED, None)]]
        self.start(
            BY_HAND,
            "as somebody typed it",
            signs_in_as,
            commands=commands,
            computer_use=computer_use,
        )

    def stop(self, why: str = "stopped") -> None:
        if self.runs:
            self._ended = (self._clock.now, why)

    def _said(self) -> tuple[float, str, str | None] | None:
        """Its last word: when it was written, the phase and the reason.
        None where this start has written nothing yet."""
        if self._started_at is None:
            return None
        if self._ended is not None:
            return (self._ended[0], local_state.STOPPED, self._ended[1])
        said = self.comes_to[min(self.starts, len(self.comes_to)) - 1]
        since = self._clock.now - self._started_at
        reached = [(after, phase, why) for after, phase, why in said if after <= since]
        if not reached:
            return None
        after, phase, why = reached[-1]
        return (self._started_at + after, phase, why)

    @property
    def runs(self) -> bool:
        """Whether its process is there: started, not stopped, and not
        ended by itself with a last word."""
        if self._started_at is None or self._ended is not None:
            return False
        said = self._said()
        return said is None or said[1] != local_state.STOPPED

    def read(self) -> local_state.State | None:
        said = self._said()
        if said is None:
            return self.before
        at, phase, why = said
        return self.state(phase, why, at=at if phase == local_state.STOPPED else None)


class Systemd:
    """systemd's manager for the account, as `systemctl --user` answers.

    It starts the unit as it last read it, not as the file is now, and
    reads a unit it has never read when it is told to start it."""

    def __init__(self, world: World) -> None:
        self.world = world
        # What systemctl says where it can't reach the manager.
        self.no_manager: str | None = None
        # No systemctl on this computer.
        self.missing = False
        self.enabled = False
        # The unit's text as systemd last read it.
        self.read: str | None = None
        # What it runs: the AutoGPT its daemon is for, and the process.
        self.runs: tuple[str, int] | None = None
        # What it says to a verb it refuses.
        self.refuses: dict[str, str] = {}
        # A process it runs the unit as that is not the daemon the world
        # has for the AutoGPT: a start of the unit on its way out, beside
        # a daemon somebody started by hand.
        self.another_process: int | None = None
        # What loginctl says of whether the account lingers; None where
        # it gives no answer.
        self.linger: str | None = "no"
        self.calls: list[str] = []
        # What happens on the computer as systemd is asked what it has of
        # the unit, handed how many times it was asked before.
        self.meanwhile: Callable[[int], None] | None = None
        self.looks = 0

    @property
    def file(self) -> Path:
        return self.world.home / ".config" / "systemd" / "user" / UNIT

    def _on_disk(self) -> str | None:
        try:
            return self.file.read_text(encoding="utf-8")
        except OSError:
            return None

    def _pid(self) -> int | None:
        """The process it runs the service as, where that still runs."""
        if self.another_process is not None:
            return self.another_process
        if self.runs is None:
            return None
        address, pid = self.runs
        daemon = self.world.daemons(address)
        return pid if daemon.runs and daemon.pid == pid else None

    def __call__(self, argv: Sequence[str], timeout: float) -> Any:
        self.calls.append(" ".join(argv))
        if argv[0] == "loginctl":
            assert list(argv) == ["loginctl", "show-user", str(UID), "--property=Linger"]
            if self.linger is None:
                return result(None, failure="`loginctl` was not found on PATH")
            return result(0, f"Linger={self.linger}\n")
        assert list(argv[:2]) == ["systemctl", "--user"], argv
        if self.missing:
            return result(None, failure="`systemctl` was not found on PATH")
        if self.no_manager is not None:
            return result(1, self.no_manager)
        verb = argv[2]
        if verb in self.refuses:
            if verb == "restart":
                # It stops what runs first, and that is done by the time
                # the start fails.
                self._stop()
            return result(1, self.refuses[verb])
        if verb == "show":
            assert list(argv[4:]) == [UNIT], argv
            if self.meanwhile is not None:
                self.meanwhile(self.looks)
            self.looks += 1
            return result(0, self._shown(argv[3]))
        if verb == "daemon-reload":
            self.read = self._on_disk()
            return result(0)
        if verb == "enable":
            assert list(argv[3:]) == [UNIT], argv
            if self._on_disk() is None:
                return result(1, f"Failed to enable unit: Unit file {UNIT} does not exist.")
            self.enabled = True
            return result(0, f"Created symlink default.target.wants/{UNIT}.\n")
        if verb == "restart":
            assert list(argv[3:]) == [UNIT], argv
            self.start()
            return result(0)
        raise AssertionError(f"systemctl was asked for something `connect` has no use for: {argv}")

    def _shown(self, asked: str) -> str:
        assert asked.startswith("--property="), asked
        pid = self._pid()
        on_disk = self._on_disk()
        if pid is not None:
            active = "active"
        else:
            active = "failed" if self.runs is not None else "inactive"
        answers = {
            "ActiveState": active,
            "MainPID": str(pid or 0),
            "NeedDaemonReload": "yes" if self.read is not None and on_disk != self.read else "no",
            "UnitFileState": ("enabled" if self.enabled else "disabled") if on_disk else "",
        }
        return "".join(
            f"{name}={answers[name]}\n" for name in asked.removeprefix("--property=").split(",")
        )

    def _stop(self) -> None:
        self.another_process = None
        if self.runs is not None:
            address, pid = self.runs
            if self.world.daemons(address).pid == pid:
                self.world.daemons(address).stop()

    def start(self) -> None:
        """Start the unit as it was last read, in place of what runs."""
        self._stop()
        if self.read is None:
            self.read = self._on_disk()
        assert self.read is not None, "systemd was told to start a unit that is not there"
        # As systemd reads a unit: a line ends at a line feed, and at nothing
        # else a path may hold (splitlines() ends one at U+2028 as well).
        line = next(line for line in self.read.split("\n") if line.startswith("ExecStart="))
        self.runs = self.world.start(shlex.split(line.removeprefix("ExecStart="))[1:])

    def did(self) -> list[str]:
        """What it was told to do, without what it was only asked."""
        return [call for call in self.calls if call.split()[2] != "show"]


class Launchd:
    """launchd, as `launchctl` answers for the account 501.

    It runs a job as it was loaded, whatever its file says now, and keeps
    a job off that was turned off, at this login and the next."""

    def __init__(self, world: World) -> None:
        self.world = world
        # The sessions the job is loaded in (gui/501, user/501), each with
        # the arguments it was loaded with.
        self.loaded: dict[str, list[str]] = {}
        # What it runs: the session, the AutoGPT its daemon is for, and the
        # process.
        self.runs: tuple[str, str, int] | None = None
        # Turned off, as `launchctl disable` leaves it.
        self.off = False
        # Whether somebody is logged in at the Mac's screen as the account.
        self.login = True
        self.missing = False
        self.refuses: dict[str, tuple[int, str]] = {}
        # The sessions a job under the earlier label is loaded in, and
        # whether launchd can be asked about it.
        self.former: set[str] = set()
        self.former_cannot_be_asked = False
        # launchctl gives no answer for the login session itself.
        self.session_cannot_be_asked = False
        # Nor for the job in the background session.
        self.background_cannot_be_asked = False
        self.calls: list[str] = []

    @property
    def file(self) -> Path:
        return self.world.home / "Library" / "LaunchAgents" / f"{LABEL}.plist"

    @property
    def former_file(self) -> Path:
        return self.world.home / "Library" / "LaunchAgents" / f"{FORMER_LABEL}.plist"

    def _pid(self, session: str) -> int | None:
        if self.runs is None or self.runs[0] != session:
            return None
        _session, address, pid = self.runs
        daemon = self.world.daemons(address)
        return pid if daemon.runs and daemon.pid == pid else None

    def __call__(self, argv: Sequence[str], timeout: float) -> Any:
        self.calls.append(" ".join(argv))
        assert argv[0] == "launchctl", argv
        if self.missing:
            return result(None, failure="`launchctl` was not found on PATH")
        verb = argv[1]
        if verb in self.refuses:
            return result(*self.refuses[verb])
        if verb == "print":
            return self._printed(argv[2])
        if verb == "print-disabled":
            assert argv[2] == f"gui/{UID}", argv
            if not self.login:
                return self._no_session()
            return result(
                0,
                "disabled services = {\n"
                '\t"com.apple.ScreenSharing.Agent" => disabled\n'
                f'\t"{LABEL}" => {"disabled" if self.off else "enabled"}\n'
                "}\nlogin item associations = {\n}\n",
            )
        if verb == "enable":
            assert list(argv[2:]) == [f"gui/{UID}/{LABEL}"], argv
            if not self.login:
                return self._no_session()
            self.off = False
            return result(0)
        if verb == "bootstrap":
            return self._bootstrapped(argv[2], argv[3])
        if verb == "bootout":
            session, _slash, label = argv[2].rpartition("/")
            if label == FORMER_LABEL:
                self.former.discard(session)
                return result(0)
            self.stop(session)
            self.loaded.pop(session, None)
            return result(0)
        raise AssertionError(f"launchctl was asked for something `connect` has no use for: {argv}")

    def _printed(self, target: str) -> Any:
        if target.count("/") == 1:
            # The session itself.
            assert target == f"gui/{UID}", target
            if self.session_cannot_be_asked:
                return result(
                    None, failure=f"`launchctl print {target}` did not finish within 10 s"
                )
            return result(0, "gui/501 = {\n}\n") if self.login else self._no_session()
        session, _slash, label = target.rpartition("/")
        if label == FORMER_LABEL:
            if self.former_cannot_be_asked:
                return result(
                    None, failure=f"`launchctl print {target}` did not finish within 10 s"
                )
            return result(0, f"{target} = {{\n}}\n") if session in self.former else self._none()
        assert label == LABEL, target
        if self.background_cannot_be_asked and session == f"user/{UID}":
            return result(None, failure=f"`launchctl print {target}` did not finish within 10 s")
        if session not in self.loaded:
            return self._none()
        pid = self._pid(session)
        arguments = "".join(f"\t\t{argument}\n" for argument in self.loaded[session])
        running = f"\tstate = running\n\tpid = {pid}\n" if pid else "\tstate = not running\n"
        return result(
            0,
            f"{target} = {{\n\tactive count = {1 if pid else 0}\n\ttype = LaunchAgent\n{running}"
            f"\targuments = {{\n{arguments}\t}}\n\tlast exit code = 0\n}}\n",
        )

    def _bootstrapped(self, session: str, plist: str) -> Any:
        if session == f"gui/{UID}" and not self.login:
            return result(125, "Bootstrap failed: 125: Domain does not support specified action")
        if self.off:
            return result(5, "Bootstrap failed: 5: Input/output error")
        if session in self.loaded:
            return result(37, "Bootstrap failed: 37: Operation already in progress")
        # launchd reads the file it is handed.
        entry = plistlib.loads(Path(plist).read_bytes())
        assert entry["Label"] == LABEL
        self.loaded[session] = list(entry["ProgramArguments"])
        self.start(session)
        return result(0)

    def start(self, session: str) -> None:
        """Start the job as it was loaded in that session."""
        self.stop(session)
        started = self.world.start(self.loaded[session][1:])
        self.runs = None if started is None else (session, *started)

    def stop(self, session: str) -> None:
        if self.runs is not None and self.runs[0] == session:
            _session, address, pid = self.runs
            if self.world.daemons(address).pid == pid:
                self.world.daemons(address).stop()
            self.runs = None

    @staticmethod
    def _no_session() -> Any:
        return result(113, "Could not find domain for user gui: 501")

    @staticmethod
    def _none() -> Any:
        return result(113, "Could not find service")

    def did(self) -> list[str]:
        return [call for call in self.calls if not call.split()[1].startswith("print")]


class SignIn:
    """The sign-in in a browser: what it was handed to send the person to
    its page with is called, as the real one calls it, and then it ends as
    the test says. `meanwhile` is what happens on the computer while the
    person signs in, which can take minutes."""

    def __init__(self) -> None:
        self.times = 0
        self.ends_with: BaseException | None = None
        self.meanwhile: Callable[[], None] | None = None

    def __call__(self, ask: Callable[[str, int], None]) -> None:
        self.times += 1
        ask(ADDRESS, PORT)
        if self.meanwhile is not None:
            self.meanwhile()
        if self.ends_with is not None:
            raise self.ends_with


class World:
    """A computer `connect` runs on, with everything it reaches stood in."""

    def __init__(self, home: Path, platform: str) -> None:
        self.home = home
        self.platform = platform
        self.clock = Clock()
        self._daemons: dict[str, Daemon] = {}
        self._next_pid = 4000
        self.systemd = Systemd(self)
        self.launchd = Launchd(self)
        self.manager: Any = self.launchd if platform == "darwin" else self.systemd
        self.sign_in = SignIn()
        # Whether a sign-in is kept, or what the keychain fails with.
        self.kept: bool | BaseException = False
        self.keychain_read = 0
        self.environ: dict[str, str] = {"DISPLAY": ":0"} if platform != "darwin" else {}
        self.browser: list[str] = []
        self.browser_opens: bool | BaseException = True
        self.said: list[str] = []
        # What this run is given: the options that name its AutoGPT, and
        # a config file, with the AutoGPT that file names now.
        self.options: tuple[str, ...] = ()
        # The words it gives for commands and computer use, which the
        # entry's `start` gets (`--disable-shell`).
        self.switches: tuple[str, ...] = ()
        self.config_path: Path | None = None
        self.config_file_names = HOSTED_PLATFORM_URL
        # The file's other settings, as it holds them now.
        self.config_file_says: dict[str, Any] = {}
        self.notes: tuple[str, ...] = ()
        self.log = home / "logs" / "autogpt.err.log"
        # What happens on the computer just after the daemon's state was
        # read, handed how many times it was read before: between a look
        # and what `connect` does next.
        self.after_a_read: Callable[[int], None] | None = None
        self.reads = 0

    # ── The daemons, by the AutoGPT each is for ──────────────────────────

    def daemons(self, address: str) -> Daemon:
        if address not in self._daemons:
            self._daemons[address] = Daemon(self.clock, address)
        return self._daemons[address]

    def _named(self, arguments: Sequence[str], after: Sequence[str] = ()) -> ShimConfig:
        """The settings a daemon started with these arguments comes to,
        and with the words `after` its `start`: the two that turn commands
        and computer use off."""
        assert set(after) <= set(_TURNS_OFF), after
        given = dict(zip(arguments[0::2], arguments[1::2], strict=False))
        address = given.get("--platform-url")
        if address is None:
            address = self.config_file_names if "--config" in given else HOSTED_PLATFORM_URL
        from_the_file = self.config_file_says if "--config" in given else {}
        off = {_TURNS_OFF[word]: False for word in after}
        return ShimConfig(
            platform_url=address,
            platform_oauth_url=given.get("--platform-oauth-url"),
            **{**from_the_file, **off},
        )

    def _comes_to(self, arguments: Sequence[str]) -> ShimConfig:
        """What a daemon started with a service's arguments comes to:
        the ones before `start`, and the words after it."""
        at = list(arguments).index("start")
        return self._named(arguments[:at], arguments[at + 1 :])

    @property
    def address(self) -> str:
        """The AutoGPT this run is asked to connect the computer to."""
        return self._named(self._arguments()).platform_url

    @property
    def daemon(self) -> Daemon:
        return self.daemons(self.address)

    def _arguments(self) -> list[str]:
        named = ["--config", str(self.config_path)] if self.config_path is not None else []
        return [*named, *self.options]

    def start(self, arguments: Sequence[str]) -> tuple[str, int] | None:
        """What a service manager's start of the program with these
        arguments comes to: a daemon for the AutoGPT they name, as a new
        process, which says what it was started as. Where a daemon for it
        runs already, the new one ends at once, as the real one does."""
        config = self._comes_to(arguments)
        daemon = self.daemons(config.platform_url)
        if daemon.runs:
            return None
        self._next_pid += 1
        daemon.start(
            self._next_pid,
            local_state.name_of_a_start(config, list(arguments)),
            local_state.name_of_a_sign_in(config),
            commands=config.enable_shell,
            computer_use=config.enable_computer_use,
        )
        return (config.platform_url, self._next_pid)

    def by_hand(self, *, commands: bool = True, computer_use: bool = False) -> None:
        """Somebody started AutoGPT in a terminal, for the AutoGPT this
        run is asked for and with the sign-in it would use, and it is
        connected. `commands` and `computer_use` are what that one has
        on."""
        self.daemon.by_hand(
            local_state.name_of_a_sign_in(self._named(self._arguments())),
            commands=commands,
            computer_use=computer_use,
        )

    # ── The run ──────────────────────────────────────────────────────────

    def _kept(self) -> bool:
        self.keychain_read += 1
        if isinstance(self.kept, BaseException):
            raise self.kept
        if self.sign_in.times and self.sign_in.ends_with is None:
            return True
        return self.kept

    def _open(self, address: str) -> bool:
        self.browser.append(address)
        if isinstance(self.browser_opens, BaseException):
            raise self.browser_opens
        return self.browser_opens

    def typed(self, command: str) -> str:
        return shlex.join(["autogpt-shim", *self._arguments(), command])

    @property
    def entry(self) -> connect.Entry:
        return connect.wanted_entry(
            self.platform,
            self.config_path,
            self.options,
            run=self.manager,
            home=self.home,
            # What a daemon started with the entry's arguments comes to
            # on this computer.
            comes_to=self._comes_to,
            start_args=self.switches,
        )

    def connect(self) -> int:
        computer = connect.Computer(
            platform=self.platform,
            run=self.manager,
            say=self.said.append,
            uid=UID,
            environ=self.environ,
            clock=self.clock,
            monotonic=self.clock,
            sleep=self.clock.sleep,
            open_browser=self._open,
        )
        return connect.Connect(
            computer,
            entry=self.entry,
            kept=self._kept,
            sign_in=self.sign_in,
            state=self._read,
            typed=self.typed,
            log=self.log,
            notes=self.notes,
            home=self.home,
        ).run()

    def _read(self) -> local_state.State | None:
        read = self.daemon.read()
        before, self.reads = self.reads, self.reads + 1
        if self.after_a_read is not None:
            self.after_a_read(before)
        return read

    def connected_before(self) -> None:
        """As a first run left it: signed in, the entry written and taken
        by the service manager, and its daemon connected."""
        self.kept = True
        assert self.connect() == connect.CONNECTED, self.said
        self.forget()

    def forget(self) -> None:
        """Forget what was said and asked so far."""
        self.said.clear()
        self.manager.calls.clear()
        self.browser.clear()
        self.keychain_read = 0
        self.reads = 0
        self.systemd.looks = 0
