"""`autogpt-shim connect`: connect this computer to AutoGPT in one command.

A Mac or a Linux computer took four: install, `auth`, `start`, and then a
config file and `install` to have it start at login, with the service
manager's own command to turn that on. `connect` does what comes after the
install, and the setup card's one command runs it as soon as the install is
in place (frontend/public/local-pc/install.sh). It:

1. signs this computer in, if no sign-in is kept for the AutoGPT it was
   given: in a browser it opens, or, where there is no screen to open one
   on, at an address it prints;
2. writes the start-at-login entry (install.install_autostart), with the
   addresses it was given, and has the service manager take it: systemd's
   manager for the account on Linux, launchd on macOS;
3. starts AutoGPT through that service manager, and waits until the daemon
   says it is connected, in the state `status` reads (local_state).

It asks the person for something only where it can't do it itself, and
then says what and why: no keychain, or a locked one; a sign-in AutoGPT
refused; no service manager it can reach (a container, a session that is
no login, a Mac nobody is logged in at). Each of those ends with what is
true of the computer and the one command that goes on from there.

Run again on a computer that is connected and set to start at login, it
changes nothing and says so. It looks at the connection before it looks at
the keychain, so such a run doesn't read the sign-in either.

Everything it reaches of the computer is handed to it (Computer, and the
callables Connect takes), so the tests run it on every OS with stand-ins
for systemctl and launchctl. Windows has the app, which does all this
itself, and `connect` says so there.

What it prints is read by people: AutoGPT, this computer, sign-in,
keychain. A command is named only where the person has to type it.
"""

from __future__ import annotations

import logging
import os
import shlex
import shutil
import sys
import threading
import time
import webbrowser
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import keyring.errors
from pydantic import ValidationError

from . import install, local_state

if TYPE_CHECKING:
    from .config import ShimConfig

# What `connect` ends with: this computer is connected and set to start at
# login; something is left, for the person to do or for AutoGPT, which has
# not connected yet; a setting it can't go by (EX_CONFIG, as the other
# commands end for one); stopped with Ctrl+C.
CONNECTED = 0
NOT_CONNECTED = 1
SETTING = 78
INTERRUPTED = 130

# How long the daemon gets to say it is connected, once it is started, and
# how often its state is read meanwhile.
CONNECT_SECONDS = 60.0
POLL_SECONDS = 0.5
# How long the keychain gets to answer whether a sign-in is kept, and after
# how long of that the person is told what is being waited for. A keychain
# that is locked may ask for a password on the computer's screen, which
# nobody may be at.
KEYCHAIN_SECONDS = 60.0
KEYCHAIN_HINT_SECONDS = 3.0
# How long one question to a service manager may take, how long it gets to
# start the service, and how long to stop the one that runs and start it
# again (systemd gives a service 90 s to stop).
ASK_SECONDS = 10.0
START_SECONDS = 30.0
START_AGAIN_SECONDS = 130.0

# The two addresses the setup card's command gives, by the setting each is.
ADDRESS_OPTIONS = {"platform_url": "--platform-url", "platform_oauth_url": "--platform-oauth-url"}
# The daemon's last words after which no wait brings a connection: the
# reasons that leave no sign-in, and the ones no restart clears.
_NO_WAIT_HELPS = local_state.NO_SIGN_IN | {"setting", "outdated", "replaced"}

# ── What it says ─────────────────────────────────────────────────────────────

SAYS_CONNECTED = (
    "This computer is connected to AutoGPT, and connects by itself each time you log in. "
    "You can close this terminal."
)
SAYS_ALREADY_CONNECTED = (
    "This computer is already connected to AutoGPT, and set to connect each time you log in. "
    "Nothing was changed."
)
SAYS_CONNECTED_BY_HAND = (
    "This computer is connected to AutoGPT now, by an AutoGPT that was started by hand"
)
SAYS_SIGNED_IN = "Signed in."
SAYS_WAITING_FOR_SIGN_IN = "Waiting for you to sign in there, for up to 5 minutes..."
SAYS_WAITING_FOR_KEYCHAIN = (
    "Waiting for this computer's keychain, which may be asking for your password on its screen..."
)
SAYS_SIGNING_IN_AGAIN = (
    "AutoGPT no longer accepts the sign-in this computer had, so it has to sign in again."
)
SAYS_NOT_SIGNED_IN = (
    "AutoGPT is installed on this computer, but it is not signed in and not set to start at "
    "login."
)
SAYS_NOT_SIGNED_IN_BUT_AT_LOGIN = (
    "AutoGPT is installed on this computer and set to start at login, but it is not signed "
    "in, so it does not connect."
)
SAYS_WAITING_TO_CONNECT = "Waiting for this computer to connect to AutoGPT..."
SAYS_SET_UP = "AutoGPT is signed in on this computer and starts each time you log in"
SAYS_START_IT_YOURSELF = (
    "To connect this computer now, start AutoGPT yourself. It stays connected for as long "
    "as this runs:"
)
SAYS_WINDOWS = (
    "On Windows, AutoGPT is an app, which signs this computer in and starts at login by "
    "itself. Download it from the Local PC setup in AutoGPT. This command is for a Mac or "
    "a Linux computer."
)
SAYS_KEEPS_RUNNING_WHILE_LOGGED_IN = (
    "AutoGPT runs here while you are logged in to this computer. To keep it running after "
    "you log out, run: loginctl enable-linger"
)


def says_refused_address(option: str) -> str:
    what = "connect to" if option == "--platform-url" else "sign in at"
    return (
        f"{option} is not an address AutoGPT can {what}. It has to start with https:// (or "
        "with http://, for an address on this computer itself) and hold no space, user "
        'name, password, "?" or "#". Nothing was signed in or started.'
    )


def says_how_to_unlock(platform: str) -> str:
    if platform == "darwin":
        return (
            "Unlock the keychain by logging in at this Mac's screen, or in this terminal with "
            '"security unlock-keychain", then run this again:'
        )
    return "Unlock the keychain by logging in at this computer's own desktop, then run this again:"


# ── The command ──────────────────────────────────────────────────────────────


def run(args: Any) -> int:
    """`autogpt-shim connect`, from the parsed command line. Returns the
    exit status."""
    from . import cli
    from .config import environment_settings
    from .doctor import _printable

    def say(text: str) -> None:
        # A path or AutoGPT's own reason for a refusal, in any language,
        # whatever stdout's encoding carries.
        print(_printable(text), flush=True)

    # What the program has said so far (its warning) goes out before
    # anything this says on the other stream: into a pipe or a file, a
    # refusal would otherwise come out ahead of it.
    sys.stdout.flush()
    platform = install._current_platform_for_install()
    typed = _typed_with(args)
    if platform == "windows":
        say(SAYS_WINDOWS)
        return NOT_CONNECTED
    if platform not in ("linux", "wsl2", "darwin"):
        say(
            f"AutoGPT can't set itself to start at login on this kind of computer ({platform}). "
            "Sign this computer in, then start it:"
        )
        say(f"  {typed('auth')}")
        say(f"  {typed('start')}")
        return NOT_CONNECTED
    _quiet_the_request_log()
    config = _config(args)
    if config is None:
        return SETTING
    environment = environment_settings()
    config_file = args.config if args.config is not None else install.default_config_path()
    if not _the_service_can_start_with(args, config, environment, config_file):
        return SETTING
    global_args = cli._service_global_args(args, environment)
    computer = Computer(platform=platform, run=install.run_command, say=say, uid=install._user_id())
    try:
        entry = wanted_entry(platform, args.config, global_args, run=computer.run)
    except ValueError:
        # A control character in a path or an address (install.render_template).
        print(
            "Configuration error: a path or an address this run was given holds a character "
            "that can't be written into the start-at-login entry.",
            file=sys.stderr,
        )
        return SETTING
    carried = {setting for _flag, setting in cli._SERVICE_OPTIONS}
    connect = Connect(
        computer,
        entry=entry,
        kept=_kept_sign_in_of(config),
        sign_in=_sign_in_to(config),
        state=lambda: local_state.read(local_state.folder(config)),
        typed=typed,
        log=install.default_stderr_log(),
        notes=tuple(_settings_left_behind(environment, carried, config_file)),
    )
    try:
        return connect.run()
    except KeyboardInterrupt:
        say("")
        say("Stopped before this computer was connected. To go on:")
        say(f"  {typed('connect')}")
        return INTERRUPTED


def _quiet_the_request_log() -> None:
    """Keep the HTTP client's line for each request out of the terminal:
    what `connect` prints is read by a person, and that line names the
    address the sign-in is exchanged at. A log level below INFO, which
    somebody asked for, still shows it."""
    if logging.getLogger().getEffectiveLevel() >= logging.INFO:
        for name in ("httpx", "httpcore"):
            logging.getLogger(name).setLevel(logging.WARNING)


def _typed_with(args: Any) -> Callable[[str], str]:
    """How a command of this program is typed in this terminal to reach the
    same AutoGPT: the options this run was given, and the program by its
    name where that name runs it here, else by its full path. Straight
    after a first install the name is on no PATH yet."""
    from . import cli

    program = install.resolve_shim_command()
    found = shutil.which("autogpt-shim")
    if found and len(program) == 1 and _same_file(found, program[0]):
        program = ("autogpt-shim",)
    options: list[str] = []
    if args.config is not None:
        options += ["--config", str(args.config)]
    options += cli._service_global_args(args, {})

    def typed(command: str) -> str:
        return shlex.join([*program, *options, command])

    return typed


def _same_file(one: str, other: str) -> bool:
    try:
        return os.path.samefile(one, other)
    except OSError:
        return False


def _config(args: Any) -> ShimConfig | None:
    """The settings `connect` goes by, or None once it has said why they
    can't be used. An address the command line gave is named by its option,
    and never repeated: one with a password in it is not one to print."""
    from . import cli
    from .config import ConfigFileError

    try:
        config = cli._build_config(args)
    except ValidationError as exc:
        for error in exc.errors(include_input=False, include_context=False, include_url=False):
            setting = ".".join(str(part) for part in error["loc"])
            option = ADDRESS_OPTIONS.get(setting)
            if option is not None and getattr(args, setting, None) is not None:
                print(says_refused_address(option), file=sys.stderr)
            else:
                print(f"Configuration error ({setting}): {error['msg']}", file=sys.stderr)
        return None
    except ConfigFileError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return None
    if config.session_id and config.session_id.strip():
        # Its daemon keeps no state to wait on, and holds one chat's
        # connection, not the computer's.
        print(
            '"connect" is for this computer\'s own connection to AutoGPT, and a session_id is '
            "set (with --session-id, AUTOGPT_SHIM_SESSION_ID or in the config file), which "
            "ties it to one chat. Take it out, then run this again.",
            file=sys.stderr,
        )
        return None
    return config


def _the_service_can_start_with(
    args: Any, config: ShimConfig, environment: dict[str, Any], config_file: Path
) -> bool:
    """Whether AutoGPT started at login would come to the settings this
    run has, as `install` checks before it writes the entry: it starts in
    another folder, and without this terminal's environment. Asked before
    anything is done, so that a run that can't end well signs nobody in."""
    from . import cli
    from .config import environment_variable

    if (
        args.allowed_root is None
        and "allowed_root" not in environment
        and not config.allowed_root.is_absolute()
    ):
        print(
            f"Configuration error: allowed_root in {config_file} is {config.allowed_root}, "
            "a relative path, which AutoGPT started at login would take from the folder it "
            "starts in. Make it absolute there, or pass --allowed-root.",
            file=sys.stderr,
        )
        return False
    left_out = [name for name in cli._UNCARRIED_DEPLOYMENT_SETTINGS if name in environment]
    for name in left_out:
        print(
            f"Configuration error: {environment_variable(name)} is set in this terminal, but "
            "AutoGPT started at login doesn't get this terminal's settings, so it would look "
            f"for another AutoGPT's sign-in. Set it in {config_file} instead.",
            file=sys.stderr,
        )
    return not left_out


def _settings_left_behind(
    environment: dict[str, Any], carried: set[str], config_file: Path
) -> list[str]:
    from .config import environment_variable

    return [
        f"Note: {environment_variable(setting)} is set in this terminal, but AutoGPT started at "
        f"login doesn't get this terminal's settings. Set it in {config_file} to keep it."
        for setting in sorted(set(environment) - carried)
    ]


def _kept_sign_in_of(config: ShimConfig) -> Callable[[], bool]:
    def kept() -> bool:
        from .auth import KeychainTokenStore

        return KeychainTokenStore(config).signed_in()

    return kept


def _sign_in_to(config: ShimConfig) -> Callable[[Callable[[str, int], None]], None]:
    def sign_in(ask: Callable[[str, int], None]) -> None:
        from .auth import KeychainTokenStore, OAuthFlow

        OAuthFlow(config=config, token_store=KeychainTokenStore(config)).run(ask=ask)

    return sign_in


# ── The start-at-login entry ─────────────────────────────────────────────────


@dataclass(frozen=True)
class Entry:
    """The start-at-login entry as this run wants it: its file, what the
    file is to hold, and what writes it."""

    path: Path
    text: str
    write: Callable[[], object]

    @property
    def as_wanted(self) -> bool:
        try:
            return self.path.read_text(encoding="utf-8") == self.text
        except (OSError, ValueError):
            return False


def wanted_entry(
    platform: str,
    config_path: Path | None,
    global_args: tuple[str, ...],
    *,
    run: install.CommandRunner,
    home: Path | None = None,
) -> Entry:
    """The entry `install` would write for these options. `connect` writes
    it only where the file doesn't hold it already, so that a second run
    changes nothing: the service manager reads an entry it is handed, and
    AutoGPT is started again for one that changed."""
    template = "launchd.plist.template" if platform == "darwin" else "systemd.service.template"
    context = install.build_context(config_path, global_args=global_args)

    def write() -> object:
        return install.install_autostart(
            config_path=config_path,
            home=home,
            platform_name=platform,
            global_args=global_args,
            run=run,
        )

    return Entry(
        path=install.target_path_for(platform, home),
        text=install.render_template(template, context),
        write=write,
    )


# ── The service managers ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class Computer:
    """What `connect` reaches of the computer it runs on."""

    platform: str
    # Runs one command of the service manager's (install.run_command).
    run: install.CommandRunner
    say: Callable[[str], None]
    # The account's ID, which names its sessions to launchd, and the account
    # to systemd's login manager.
    uid: int = 0
    environ: Mapping[str, str] = field(default_factory=lambda: os.environ)
    clock: Callable[[], float] = time.time
    monotonic: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    # Looked up when the computer is made, not when this module is read:
    # what stands in for the browser then (the tests' own refusal of any
    # real one, tests/conftest.py) is what this run opens.
    open_browser: Callable[[str], bool] = field(default_factory=lambda: webbrowser.open)


@dataclass(frozen=True)
class Service:
    """What the service manager says of AutoGPT's service."""

    # Whether it could be asked at all.
    reachable: bool
    # Whether it starts the service at login: enabled (systemd), loaded in
    # the account's login session (launchd).
    at_login: bool = False
    # Whether the service is running now. launchd is not asked: the
    # daemon's own state says it.
    running: bool = False
    # launchd: loaded in the account's background session, where one loaded
    # over SSH lands, with no keychain and no screen.
    elsewhere: bool = False
    # The service manager's own words, where it couldn't be asked.
    said: str = ""


# Why launchd could not start the service now, where the reason is that
# nobody is logged in at the Mac's screen: the entry is written, and
# launchd loads it at that login.
NO_LOGIN_AT_THE_SCREEN = "no login at the screen"


class Systemd:
    """systemd's manager for the account (`systemctl --user`)."""

    unit = install.SYSTEMD_UNIT_NAME

    def __init__(self, computer: Computer, entry: Entry) -> None:
        self._run = computer.run

    def look(self) -> Service:
        state = self._run(
            ["systemctl", "--user", "show", "--property=ActiveState", self.unit], ASK_SECONDS
        )
        if not state.succeeded:
            return Service(reachable=False, said=state.said())
        states = [
            line.partition("=")[2].strip()
            for line in state.output.splitlines()
            if line.startswith("ActiveState=")
        ]
        if not states:
            return Service(
                reachable=False,
                said="`systemctl --user show` didn't say whether AutoGPT is running",
            )
        enabled = self._run(["systemctl", "--user", "is-enabled", self.unit], ASK_SECONDS)
        return Service(
            reachable=True,
            at_login=enabled.succeeded and enabled.output.split()[:1] == ["enabled"],
            running=states[0] not in install._SYSTEMD_NOT_RUNNING,
        )

    def start(self, seen: Service, *, entry_changed: bool, live: bool) -> str | None:
        """Have systemd start the service at login and now. Returns why it
        didn't, or None."""
        if entry_changed:
            read = self._run(["systemctl", "--user", "daemon-reload"], ASK_SECONDS)
            if not read.succeeded:
                return f"systemd did not read the new entry. It said: {read.said()}"
        if not (seen.at_login and seen.running):
            on = self._run(["systemctl", "--user", "enable", "--now", self.unit], START_SECONDS)
            if not on.succeeded:
                return f"systemd did not turn it on. It said: {on.said()}"
        if entry_changed and seen.running:
            # It runs with what the entry held before.
            return self.start_again()
        return None

    def start_again(self) -> str | None:
        again = self._run(["systemctl", "--user", "restart", self.unit], START_AGAIN_SECONDS)
        return None if again.succeeded else f"systemd did not start it. It said: {again.said()}"


class Launchd:
    """launchd, for the account's login session (`gui/<uid>`): the one at
    the Mac's screen, which has the keychain and the screen. A LaunchAgent
    in ~/Library/LaunchAgents is loaded there at every such login, so the
    entry's file is what sets AutoGPT to start at login; loading it now is
    what starts it without one."""

    label = install.LAUNCHD_LABEL

    def __init__(self, computer: Computer, entry: Entry) -> None:
        self._run = computer.run
        self._uid = computer.uid
        self._entry = entry

    @property
    def _session(self) -> str:
        return f"gui/{self._uid}"

    @property
    def _service(self) -> str:
        return f"{self._session}/{self.label}"

    def look(self) -> Service:
        here = self._run(["launchctl", "print", self._service], ASK_SECONDS)
        if here.failure is not None:
            return Service(reachable=False, said=here.failure)
        elsewhere = self._run(["launchctl", "print", f"user/{self._uid}/{self.label}"], ASK_SECONDS)
        return Service(reachable=True, at_login=here.succeeded, elsewhere=elsewhere.succeeded)

    def start(self, seen: Service, *, entry_changed: bool, live: bool) -> str | None:
        """Have launchd load the entry in the login session, which starts
        the service, or start the one that is loaded and not running.
        Returns why it didn't, or None."""
        loaded = seen.at_login
        if seen.elsewhere or (entry_changed and loaded):
            # launchd keeps what the entry held when it was loaded, so one
            # that changed is let go of and loaded again. So is one loaded
            # in the background session, which is moved to the login's.
            let_go = install._stop_launchd(self._run, label=self.label, uid=self._uid)
            if let_go.problem is not None:
                return f"launchd did not let go of the one it had loaded: {let_go.problem}"
            loaded = False
        if loaded:
            if live:
                return None
            # Loaded and not running: it ended for a sign-in it lacked,
            # and launchd doesn't start it again by itself after that.
            started = self._run(["launchctl", "kickstart", self._service], START_SECONDS)
            return None if started.succeeded else f"launchd said: {started.said()}"
        # One turned off earlier (`launchctl disable`, `unload -w`) is not
        # loaded, now or at login, until it is turned on.
        self._run(["launchctl", "enable", self._service], ASK_SECONDS)
        took = self._run(
            ["launchctl", "bootstrap", self._session, str(self._entry.path)], START_SECONDS
        )
        if took.succeeded:
            return None
        session = self._run(["launchctl", "print", self._session], ASK_SECONDS)
        if session.failure is None and not session.succeeded:
            return NO_LOGIN_AT_THE_SCREEN
        return f"launchd said: {took.said()}"

    def start_again(self) -> str | None:
        again = self._run(["launchctl", "kickstart", "-k", self._service], START_SECONDS)
        return None if again.succeeded else f"launchd said: {again.said()}"


# ── The steps ────────────────────────────────────────────────────────────────


class Connect:
    """One run of `connect` on a computer."""

    def __init__(
        self,
        computer: Computer,
        *,
        entry: Entry,
        # Whether a sign-in is kept for this AutoGPT. It reads the
        # keychain, which may raise, or not answer.
        kept: Callable[[], bool],
        # The sign-in in a browser, which is sent to its page by what it
        # is handed (auth.OAuthFlow.run).
        sign_in: Callable[[Callable[[str, int], None]], None],
        # The daemon's state for this AutoGPT (local_state.read).
        state: Callable[[], local_state.State | None],
        # How a command of the program is typed here (_typed_with).
        typed: Callable[[str], str],
        # Where the service's daemon logs.
        log: Path,
        notes: tuple[str, ...] = (),
    ) -> None:
        self.computer = computer
        self.entry = entry
        self._kept = kept
        self._sign_in_in_a_browser = sign_in
        self._state = state
        self._typed = typed
        self._log = log
        self._notes = notes
        manager = Launchd if computer.platform == "darwin" else Systemd
        self._service: Systemd | Launchd = manager(computer, entry)
        # Whether AutoGPT is set to start at login, as far as this run
        # knows: what a run that stops short says of the computer.
        self._at_login = False
        # Whether the computer was connected when this run began. Where it
        # then can't be set to start at login, something else connects it:
        # an AutoGPT somebody started in a terminal.
        self._connected_by_hand = False

    def run(self) -> int:
        say = self.computer.say
        seen = self._service.look()
        state = self._state()
        connected = state is not None and state.connected
        self._at_login = seen.reachable and seen.at_login
        self._connected_by_hand = connected
        for note in self._notes:
            say(note)
        if connected and self._at_login and not seen.elsewhere and self.entry.as_wanted:
            say(SAYS_ALREADY_CONNECTED)
            return CONNECTED
        signed_in_now = False
        # A computer that is connected is signed in: its keychain is not
        # asked, which may ask the person in turn.
        if not connected:
            kept = self._kept_sign_in()
            if kept is None:
                return NOT_CONNECTED
            if not kept:
                if not self._sign_in():
                    return NOT_CONNECTED
                signed_in_now = True
        if not seen.reachable:
            # Before the entry is written: with nothing to hand it to, it
            # would be a file that starts nothing.
            return self._not_started(
                f"AutoGPT is installed and signed in on {self._here()}, but was not set to "
                "start at login, and is not running",
                self._no_service_manager(seen),
            )
        began = self.computer.clock()
        changed = not self.entry.as_wanted
        if changed:
            try:
                self.entry.write()
            except (install.AutostartError, OSError, ValueError) as exc:
                reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
                return self._not_started(
                    "AutoGPT is installed and signed in on this computer, but could not be set "
                    "to start at login",
                    f"{self.entry.path} could not be written ({reason}).",
                )
        live = state is not None and state.live
        problem = self._service.start(seen, entry_changed=changed, live=live)
        if problem is not None:
            return self._could_not_start(problem)
        self._at_login = True
        say(SAYS_WAITING_TO_CONNECT)
        state = self._wait(began)
        if (
            not signed_in_now
            and state is not None
            and state.phase == local_state.STOPPED
            and state.why in local_state.NO_SIGN_IN
        ):
            # The sign-in it had is one AutoGPT took away, or no longer
            # takes: the one thing left that this run can do itself.
            say(SAYS_SIGNING_IN_AGAIN)
            if not self._sign_in():
                return NOT_CONNECTED
            began = self.computer.clock()
            problem = self._service.start_again()
            if problem is not None:
                return self._could_not_start(problem)
            say(SAYS_WAITING_TO_CONNECT)
            state = self._wait(began)
        return self._report(state)

    # ── Step 1: the sign-in ──────────────────────────────────────────────

    def _kept_sign_in(self) -> bool | None:
        """Whether a sign-in is kept, or None once it has said why the
        keychain didn't tell. The read is in a thread of its own that the
        program's end doesn't wait for: a keychain that waits to be
        unlocked, on a screen nobody is at, holds it for good."""
        answered: list[bool | Exception] = []

        def read() -> None:
            try:
                answered.append(self._kept())
            except Exception as exc:
                # Whatever a keychain's backend raises: said below.
                answered.append(exc)

        reading = threading.Thread(target=read, name="autogpt-connect-keychain", daemon=True)
        reading.start()
        reading.join(KEYCHAIN_HINT_SECONDS)
        if not answered:
            self.computer.say(SAYS_WAITING_FOR_KEYCHAIN)
            reading.join(max(0.0, KEYCHAIN_SECONDS - KEYCHAIN_HINT_SECONDS))
        if not answered:
            self._no_sign_in_for_the_keychain(None, "read")
            return None
        answer = answered[0]
        if isinstance(answer, bool):
            return answer
        self._no_sign_in_for_the_keychain(answer, "read")
        return None

    def _no_sign_in_for_the_keychain(self, problem: Exception | None, did: str) -> None:
        """Say that the keychain kept this computer from signing in, what
        is true of the computer now, and what to do. `problem` is the
        keychain's failure, or None where it gave no answer in time. Never
        the failure's own text: one from a write can hold what was being
        written."""
        say = self.computer.say
        linux = self.computer.platform != "darwin"
        keeps = "it is where AutoGPT keeps its sign-in"
        then = says_how_to_unlock(self.computer.platform)
        if problem is None:
            say(
                f"This computer's keychain did not answer within {KEYCHAIN_SECONDS:g} seconds, "
                f"and {keeps}. It may be waiting, on this computer's screen, for your password."
            )
        elif isinstance(problem, keyring.errors.NoKeyringError | keyring.errors.InitError):
            said = "This computer has no keychain, and one is where AutoGPT keeps its sign-in."
            if linux:
                said += (
                    " On Linux the keychain is the Secret Service, which GNOME Keyring and "
                    "KWallet provide and a login at the computer's own desktop unlocks."
                )
            say(said)
            then = (
                "Run this from a terminal on that desktop, or set a keychain up, then run:"
                if linux
                else "Set one up, then run this again:"
            )
        elif isinstance(problem, keyring.errors.KeyringLocked):
            say(f"This computer's keychain is locked, and {keeps}.")
        else:
            say(
                f"This computer's keychain could not be {did} ({type(problem).__name__}), and "
                f"{keeps}. It may be locked."
            )
        say(self._says_not_signed_in())
        say(then)
        say(f"  {self._typed('connect')}")

    def _says_not_signed_in(self) -> str:
        return SAYS_NOT_SIGNED_IN_BUT_AT_LOGIN if self._at_login else SAYS_NOT_SIGNED_IN

    def _sign_in(self) -> bool:
        """Sign this computer in, in a browser. Says how it went, and
        returns whether a sign-in is kept now."""
        from .auth import CallbackPortsBusy, OAuthDenied, SignInBusyError, SignInTimedOut

        say = self.computer.say
        try:
            self._sign_in_in_a_browser(self._ask)
        except OAuthDenied as exc:
            # AutoGPT's own reason, kept to printable text (auth).
            say(f"AutoGPT refused the sign-in: {exc}")
        except SignInTimedOut:
            say("Nobody signed in within 5 minutes.")
        except CallbackPortsBusy:
            say(
                "The sign-in comes back to one of the ports 41899 to 41910 on this computer, "
                "and every one of them is in use."
            )
        except SignInBusyError as exc:
            say(f"You signed in, but the sign-in could not be kept. {exc}")
        except keyring.errors.KeyringError as exc:
            self._no_sign_in_for_the_keychain(exc, "written to")
            return False
        except Exception:
            # Not its text, which can hold what AutoGPT answered with.
            say("The sign-in did not finish. Check that this computer can reach AutoGPT.")
        else:
            say(SAYS_SIGNED_IN)
            return True
        say(self._says_not_signed_in())
        say("To try again:")
        say(f"  {self._typed('connect')}")
        return False

    def _ask(self, address: str, port: int) -> None:
        """Send the person to the sign-in page: in a browser of this
        computer's, where it has a screen to open one on."""
        say = self.computer.say
        opened = False
        if self._has_a_screen():
            say(
                "Opening your browser to sign this computer in to AutoGPT. If no browser "
                "opens, open this address yourself:"
            )
            say(f"  {address}")
            try:
                opened = bool(self.computer.open_browser(address))
            except (webbrowser.Error, OSError):
                # No browser it could start. Nothing else is taken for
                # that: what the tests stand in for the browser refuses
                # by raising, and that has to end the test.
                opened = False
        else:
            say("To sign this computer in to AutoGPT, open this address in a browser:")
            say(f"  {address}")
        if not opened:
            say(
                f"The sign-in ends by sending that browser to http://localhost:{port} on this "
                "computer. If the browser is on another computer, connect to this one from it "
                f'with "ssh -L {port}:localhost:{port}" first.'
            )
        say(SAYS_WAITING_FOR_SIGN_IN)

    def _has_a_screen(self) -> bool:
        """Whether a browser opened here would show where the person is.
        On Linux that is a display, a forwarded one included, since the
        browser then runs on this computer. Without one, Python's
        `webbrowser` would start a text browser in this terminal and wait
        for it. On a Mac it is any session that didn't come in over SSH."""
        environ = self.computer.environ
        if self.computer.platform == "darwin":
            return not any(environ.get(name) for name in ("SSH_CONNECTION", "SSH_TTY"))
        return bool(environ.get("DISPLAY") or environ.get("WAYLAND_DISPLAY"))

    # ── Steps 2 and 3: at login, and now ─────────────────────────────────

    def _here(self) -> str:
        return "this Mac" if self.computer.platform == "darwin" else "this computer"

    def _no_service_manager(self, seen: Service) -> str:
        """Why the service manager can't be used."""
        if self.computer.platform == "darwin":
            return f"launchd, which would start it, could not be asked ({seen.said})."
        return (
            "the service manager that would start it (systemd's, for your account) can't be "
            f"reached from this terminal ({seen.said}). That is usual in a container, and in "
            'a session that is no login of your own ("su", say).'
        )

    def _could_not_start(self, problem: str) -> int:
        """Say what the service manager did not do, and what is left."""
        if problem != NO_LOGIN_AT_THE_SCREEN:
            return self._not_started(
                "AutoGPT is installed and signed in on this computer, but could not be set to "
                "start at login and started",
                problem,
            )
        say = self.computer.say
        if self._connected_by_hand:
            say(
                f"{SAYS_CONNECTED_BY_HAND}, and AutoGPT starts by itself the next time you log "
                "in at this Mac's screen."
            )
            return NOT_CONNECTED
        say(
            "AutoGPT is installed and signed in on this Mac, and starts the next time you log "
            "in at its screen. It is not running now: nobody is logged in there as you, and "
            "that login is where it runs."
        )
        say(SAYS_START_IT_YOURSELF)
        say(f"  {self._typed('start')}")
        return NOT_CONNECTED

    def _not_started(self, left: str, reason: str) -> int:
        """Say how the computer is left where AutoGPT could not be set to
        start at login, and why. A computer something else connects is
        connected, and is not told to start what already runs."""
        say = self.computer.say
        if self._connected_by_hand:
            say(f"{SAYS_CONNECTED_BY_HAND}, but it could not be set to start at login: {reason}")
            return NOT_CONNECTED
        say(f"{left}: {reason}")
        say(SAYS_START_IT_YOURSELF)
        say(f"  {self._typed('start')}")
        return NOT_CONNECTED

    def _wait(self, began: float) -> local_state.State | None:
        """Wait for the daemon to say it is connected, or that it stopped
        for something no wait clears. Returns its word, or None where it
        said nothing since `began`: what its file held before is an
        earlier run's last word, and not of this start."""
        computer = self.computer
        deadline = computer.monotonic() + CONNECT_SECONDS
        while True:
            state = self._state()
            if state is not None and not (state.live or state.written_at >= began):
                state = None
            if state is not None:
                if state.connected or (state.live and state.phase == local_state.PAUSED):
                    return state
                if state.phase == local_state.STOPPED and state.why in _NO_WAIT_HELPS:
                    return state
            if computer.monotonic() >= deadline:
                return state
            computer.sleep(POLL_SECONDS)

    def _report(self, state: local_state.State | None) -> int:
        say = self.computer.say
        if state is not None and state.connected:
            say(SAYS_CONNECTED)
            if self._ends_at_logout():
                say(SAYS_KEEPS_RUNNING_WHILE_LOGGED_IN)
            return CONNECTED
        if state is not None and state.live and state.phase == local_state.PAUSED:
            say(
                "AutoGPT is set to start at login on this computer, but it is paused, so it "
                "is not connected. To connect it:"
            )
            say(f"  {self._typed('resume')}")
            return NOT_CONNECTED
        if state is None or (not state.live and state.phase != local_state.STOPPED):
            # Nothing was heard of this start, or its daemon is gone
            # without a last word.
            say(f"{SAYS_SET_UP}, but it is not running. Its log says why:")
            say(f"  {self._log}")
            return NOT_CONNECTED
        if state.phase == local_state.STOPPED:
            if state.why in local_state.NO_SIGN_IN:
                say(
                    f"{SAYS_SET_UP}, but AutoGPT did not accept its sign-in, so it is not "
                    "connected. Its log says why:"
                )
            else:
                why = local_state.WHY.get(state.why or "", local_state.WHY["ended"])
                say(f'{SAYS_SET_UP}, but it is not connected. It says: "{why}" Its log:')
            say(f"  {self._log}")
            return NOT_CONNECTED
        say(
            f'{SAYS_SET_UP}, but it has not connected yet. It says: "'
            f'{local_state.describe(state)}" It keeps trying. To see how it is doing:'
        )
        say(f"  {self._typed('status')}")
        return NOT_CONNECTED

    def _ends_at_logout(self) -> bool:
        """Whether the service ends when this session does: on Linux, one
        that came in over SSH, for an account systemd doesn't keep a
        manager running for (lingering). Unknown is no."""
        computer = self.computer
        if computer.platform == "darwin" or not computer.environ.get("SSH_CONNECTION"):
            return False
        asked = computer.run(
            ["loginctl", "show-user", str(computer.uid), "--property=Linger"], ASK_SECONDS
        )
        return asked.succeeded and asked.output.strip() == "Linger=no"


__all__ = [
    "CONNECTED",
    "INTERRUPTED",
    "NOT_CONNECTED",
    "SETTING",
    "Computer",
    "Connect",
    "Entry",
    "Launchd",
    "Service",
    "Systemd",
    "run",
    "wanted_entry",
]
