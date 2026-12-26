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

It ends by saying two things of the computer, and says each only of what
makes it true:

- **Connected now, to the AutoGPT this run was given.** The daemon's own
  word: its state is kept for each AutoGPT apart, and it says there what
  it was started as (local_state.name_of_a_start).
- **Connects by itself at each login.** The service manager's own word:
  that it has the entry enabled, and has read it as it is on disk.

Neither is taken from the entry's file. The file says what a login would
start. It does not say that the service manager read it, nor that what
runs was started from it: an `install` writes it and no more, a reload or
an unload can fail after it is written, and a config file it names can be
changed under a service that runs. So there is one test for "nothing to
do" (Connect._as_this_run_would_have_it): the service manager runs the
daemon as its own process, has it enabled, and that daemon says it was
started as this run would start it. Everything else gets the whole of
step 2 and 3 again, whatever was done before: write, read, enable, start
again. Each of those is safe to repeat, so a run after one that failed
half way ends where a first run would, with nothing kept of which step
failed.

What was seen is not acted on after a wait a person can make long. The
service manager and the daemon are asked again after the sign-in, and
again before the last line is said.

It asks the person for something only where it can't do it itself, and
then says what and why: no keychain, or a locked one; a sign-in AutoGPT
refused; no service manager it can reach (a container, a session that is
no login, a Mac nobody is logged in at). Each of those ends with what is
true of the computer and the one command that goes on from there.

AutoGPT started at login gets nothing of the environment of the terminal
`connect` is run in. TERMINAL_SETTINGS says, for each setting that
environment can give the program, what `connect` does about that.

A connected computer has commands and computer use on unless a person
turned one off, so whatever loses an "off" turns it back on. `connect`
keeps one: `--disable-shell` and `--disable-computer-use` are written into
the entry, and a later run that names neither leaves each as the entry in
place has it (switches_for_the_entry). The setup card's command, pasted
again to update, is such a run. Only `--enable-shell` and
`--enable-computer-use` turn one on again.

The same holds for everything else the entry in place holds. A run takes
from it whatever it did not say itself, before anything is decided: the
config file it names first of all, which is where a person may have turned
commands off. ENTRY_OPTIONS says, for each option an entry's command can
hold, what a run does about it, and where that is not sound the run ends
before anything is done. Nothing an entry holds is dropped without a word,
but `--supervise`, which sets nothing a chat may do and is `install`'s own
for the Windows task (Held.LEFT_OUT).

What a run says, it says by its options, by its terminal's settings, and
by the config file it names. The entry fills in only what none of the
three says: a word of the entry's, taken into the new entry, is an option
there, and outranks the file. So an address in the file a run names is
the AutoGPT that run connects to, whatever the entry was for
(_said_in_its_file). A file the run takes from the entry is not something
the run said: the entry's options outrank it for the service, and so they
do for the run.

Everything it reaches of the computer is handed to it (Computer, and the
callables Connect takes), so the tests run it on every OS with stand-ins
for systemctl and launchctl. Windows has the app, which does all this
itself, and `connect` says so there.

What it prints is read by people: AutoGPT, this computer, sign-in,
keychain. A command is named only where the person has to type it.

Run as root it says so first, once, and goes on as for anybody: whose
computer it is decides that, and nothing is refused, skipped or ended
differently for it (root_warning). The installer says the same sentence
before it downloads anything, and a run it starts does not say it again.
Such a run goes by root's own home, whatever home folder sudo handed it
(as_root): it is set up for root, and nothing of another account is
written to.
"""

from __future__ import annotations

import contextlib
import copy
import enum
import io
import logging
import os
import re
import shlex
import shutil
import sys
import threading
import time
import webbrowser
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import keyring.errors
from pydantic import ValidationError

from . import as_root, install, local_state
from .auth import CALLBACK_TIMEOUT_SECONDS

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
SAYS_CONNECTED_NOW = "This computer is connected to AutoGPT now"
SAYS_CONNECTED_BY_HAND = f"{SAYS_CONNECTED_NOW}, by an AutoGPT that was started by hand"
SAYS_BY_HAND_AND_AT_LOGIN = (
    f"{SAYS_CONNECTED_BY_HAND}, and is set to connect by itself each time you log in."
)
SAYS_LEFT_RUNNING = (
    f"{SAYS_CONNECTED_NOW}, and what connects it was left running: nobody is logged in at "
    "this Mac's screen as you, and that login is where AutoGPT's own start loads it."
)
SAYS_NOT_RUNNING_ON_THIS_MAC = (
    "AutoGPT is installed and signed in on this Mac. It is not running now: nobody is logged "
    "in at this Mac's screen as you, and that login is where it runs."
)
SAYS_AT_THE_NEXT_LOGIN_THERE = (
    "AutoGPT starts by itself the next time you log in at this Mac's screen."
)
# What is said in place of "starts at each login" where the service manager
# could not be asked: unknown, and never taken for yes or for no.
SAYS_AT_LOGIN_NOT_CHECKED = (
    "Whether it connects by itself each time you log in could not be checked"
)
SAYS_SIGN_IN_NOT_READ = "Whether it is signed in can't be read until the keychain can be"
SAYS_START_AT_LOGIN_NOT_CHECKED = (
    "whether it is set to start at login could not be checked from this terminal"
)
SAYS_SIGN_IN_CANCELLED = "The sign-in was cancelled on AutoGPT's page."
# What AutoGPT's own page sends back when the person presses Cancel on it
# (the platform's `deny_authorization`). Anything else that comes back as
# `access_denied` is AutoGPT's own refusal, and carries its reason.
_CANCELLED_BY_THE_PERSON = "access_denied: User denied access"
SAYS_AN_EARLIER_VERSION_WAS_LEFT = (
    "An earlier version of AutoGPT is running on this Mac, and was left as it is. This version "
    "starts where you are logged in at the Mac's screen, and nobody is logged in there as you, "
    "so it could not take the earlier one's place. Log in at the screen, then run this again:"
)
# Of a daemon somebody started by hand that says it uses another sign-in
# than this run's: connected, and not as this run was asked to connect
# the computer. The run ends NOT_CONNECTED on it, having changed nothing.
SAYS_UNDER_ANOTHER_SIGN_IN = (
    "This computer is connected to AutoGPT under a different sign-in, by an AutoGPT that was "
    "started by hand. Stop that one, then run this again."
)


def says_by_hand_with_more_on(settings: Sequence[str]) -> str:
    """Of a daemon somebody started by hand that has on what this run's
    entry runs without (`settings`: commands, computer use): connected,
    and not as this run was asked to connect the computer. The run ends
    NOT_CONNECTED on it. The entry is written by then, so what is off is
    off from the next login whatever is done about this one."""
    return (
        "This computer is connected to AutoGPT by an AutoGPT that was started by hand, and "
        f"that one still has {' and '.join(_named(settings))} on. Stop that one, then run "
        "this again."
    )


SAYS_SIGNED_IN = "Signed in."
# How long a sign-in is waited for, as a sentence gives it. The wait is
# the sign-in's own to set (auth), in whole minutes.
SIGN_IN_MINUTES = round(CALLBACK_TIMEOUT_SECONDS / 60)
SAYS_WAITING_FOR_SIGN_IN = (
    f"Waiting for you to sign in there, for up to {SIGN_IN_MINUTES} minutes..."
)
SAYS_NOBODY_SIGNED_IN = f"Nobody signed in within {SIGN_IN_MINUTES} minutes."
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
SAYS_SIGNED_IN_ONLY = "AutoGPT is signed in on this computer"
# Of a service the service manager says it runs, whose daemon has said
# nothing this run can go by: no word yet, or one it stopped renewing. Not
# "not running", which the service manager says it is, and not "its log
# says why", which a daemon that has said nothing has not written.
SAYS_RUNS_AND_HAS_NOT_SAID = "it is running, but it has not connected yet and has not said why"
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
SAYS_LOGOUT_NOT_CHECKED = (
    "Whether AutoGPT keeps running here after you log out could not be checked. If it stops "
    "then, run: loginctl enable-linger"
)
# What that command does not give: the keychain keeps the sign-in, and a
# desktop's keychain is locked from a restart until somebody logs in there.
SAYS_AFTER_A_RESTART = (
    "After this computer restarts, AutoGPT connects once its keychain is unlocked. A "
    "desktop's own keychain is unlocked by logging in at the desktop."
)


def says_refused_address(option: str) -> str:
    what = "connect to" if option == "--platform-url" else "sign in at"
    return (
        f"{option} is not an address AutoGPT can {what}. It has to start with https:// (or "
        "with http://, for an address on this computer itself) and hold no space, user "
        'name, password, "?" or "#". Nothing was signed in or started.'
    )


def says_where_the_sign_in_ends(port: int) -> str:
    return (
        f"The sign-in ends by sending that browser to http://localhost:{port} on this "
        "computer. If the browser is on another computer, run "
        f'"ssh -N -L {port}:localhost:{port} <this computer>" there first, and keep it open '
        "while you sign in."
    )


def says_how_to_unlock(platform: str, *, connects_by_itself: bool = False) -> str:
    """What to do about a keychain that can't be read yet. On Linux, where
    AutoGPT is set to start at login, unlocking is all it takes if a
    sign-in is kept: systemd starts the service again until it can read
    the keychain, so nothing has to be run a second time."""
    if platform == "darwin":
        return (
            "Unlock the keychain by logging in at this Mac's screen, or in this terminal with "
            '"security unlock-keychain", then run this again:'
        )
    if connects_by_itself:
        return (
            "Log in at this computer's own desktop, which unlocks the keychain: if AutoGPT is "
            "signed in, it then connects by itself. If it does not, run this again:"
        )
    return "Unlock the keychain by logging in at this computer's own desktop, then run this again:"


# ── Run as root ──────────────────────────────────────────────────────────────

# What a run as root is told before anything else, on the stream a refusal
# goes to: what it says otherwise is word for word what anybody's run says.
# install.sh says the same two sentences (a test holds them together).
SAYS_AS_ROOT = (
    "Warning: you are running this as root, so AutoGPT will run as root on this computer, "
    "and so will anything a chat does on it."
)
# After it, for somebody who put `sudo` in front: they have an account of
# their own to run it from. Somebody logged in as root may have no other.
SAYS_WITHOUT_SUDO = "To set it up for your own account instead, run this again without sudo."
# Where the installer leaves its process ID once it has said the warning,
# for the build it goes on to start. Only that build's own parent is taken
# at its word, so a value left in a shell's profile, or carried into
# another terminal, silences nothing.
WARNED_OF_ROOT_BY = "AUTOGPT_SHIM_WARNED_OF_ROOT_BY"


def root_warning(environ: Mapping[str, str]) -> str | None:
    """What a run as root says first, or None where there is nothing to
    say: the run is not root's, or the installer that started it said it
    already.

    A warning and no more. Whoever sets a computer up as root may mean to,
    so the run goes on as any other does."""
    if as_root.effective_user() != 0:
        return None
    if environ.get(WARNED_OF_ROOT_BY) == str(os.getppid()):
        return None
    # sudo names the account it was run from, and root can run it too.
    came_from = environ.get("SUDO_UID", "")
    if came_from.isascii() and came_from.isdigit() and int(came_from) != 0:
        return f"{SAYS_AS_ROOT} {SAYS_WITHOUT_SUDO}"
    return SAYS_AS_ROOT


# ── The command ──────────────────────────────────────────────────────────────


# The kinds of computer `connect` has a start at login for.
_HAS_A_START_AT_LOGIN = ("linux", "wsl2", "darwin")


def run(args: Any) -> int:
    """`autogpt-shim connect`, from the parsed command line. Returns the
    exit status."""
    from .doctor import _printable

    def say(text: str) -> None:
        # A path or AutoGPT's own reason for a refusal, in any language,
        # whatever stdout's encoding carries.
        print(_printable(text), flush=True)

    # What was said so far goes out before anything this says on the
    # other stream: into a pipe or a file, a refusal would otherwise come
    # out ahead of it. (The program's own warning is not among it: a run
    # of `connect` prints none, cli.main.)
    sys.stdout.flush()
    warning = root_warning(os.environ)
    if warning is not None:
        # Before the sign-in, the entry and the start it is about, with a
        # line of its own after it.
        print(f"{warning}\n", file=sys.stderr, flush=True)
    platform = install._current_platform_for_install()
    typed = typed_with(args, _as_options(cli_switches(args)))
    if platform == "windows":
        say(SAYS_WINDOWS)
        return NOT_CONNECTED
    if platform not in _HAS_A_START_AT_LOGIN:
        say(
            f"AutoGPT can't set itself to start at login on this kind of computer ({platform}). "
            "Sign this computer in, then start it:"
        )
        say(f"  {typed('auth')}")
        say(f"  {typed('start')}")
        return NOT_CONNECTED
    _quiet_the_request_log()
    ready = _ready(args, platform, refuse=lambda line: print(line, file=sys.stderr))
    if ready is None:
        return SETTING
    config, entry, notes = ready.config, ready.entry, ready.notes
    # From here on a command is typed with the options the run goes by,
    # which are its own and what it took from the entry in place (the
    # config file that entry names), and one that starts AutoGPT with what
    # the entry holds for commands and computer use: started by hand it
    # reads no entry, and a switch that only the entry holds off would be on.
    typed = typed_with(ready.args, entry.start_args)
    computer = Computer(platform=platform, run=install.run_command, say=say, uid=install._user_id())
    connect = Connect(
        computer,
        entry=entry,
        kept=_kept_sign_in_of(config, platform),
        sign_in=_sign_in_to(config),
        state=lambda: local_state.read(local_state.folder(config)),
        typed=typed,
        log=install.default_stderr_log(),
        notes=tuple(notes),
    )
    try:
        return connect.run()
    except KeyboardInterrupt:
        say("")
        say("Stopped before this computer was connected. To go on:")
        say(f"  {typed('connect')}")
        return INTERRUPTED


def takes(args: Any) -> bool:
    """Whether `connect`, run in this terminal with the options `args`
    holds, would go on to connect the computer: this is a kind of
    computer it has a start at login for, and it goes by the settings.

    For another command that names `connect` as what to run next
    (`revoke`). Where `connect` would only end with a refusal (a
    session_id, a setting the service would not get, Windows) such a
    command names the one that works there. It is the check `connect`
    itself makes (_ready), with nothing said, so the two can't come to
    differ."""
    platform = install._current_platform_for_install()
    if platform not in _HAS_A_START_AT_LOGIN:
        return False
    return _ready(args, platform, refuse=lambda _line: None) is not None


@dataclass(frozen=True)
class Ready:
    """What a run goes by (_ready): its settings, the start-at-login entry
    it wants, and the notes to give of settings the service won't get."""

    config: ShimConfig
    entry: Entry
    notes: list[str]
    # Its options: its own, and with them whatever the entry in place
    # holds that it did not give (taking_what_it_holds). A command the run
    # prints is typed with these.
    args: Any


def _ready(args: Any, platform: str, *, refuse: Callable[[str], None]) -> Ready | None:
    """What a run goes by, or None once `refuse` was handed why it can't
    go on, a line at a time. Nothing is signed in, written or started
    here.

    The entry that is in place is read first. What its command holds and
    this run did not give is taken as this run's own before anything is
    made of the options (ENTRY_OPTIONS): the settings, the sign-in, the
    name of the start, the entry and every command the run prints go by
    them. So a run that says nothing new wants the entry it finds.

    What the run gave is what its options, its terminal and the config
    file it names say (_said_in_its_file). Nothing of the entry's is put
    in the place of any of them."""
    from . import cli
    from .config import ConfigFileError, environment_settings

    try:
        environment = environment_settings()
    except ConfigFileError:
        # `_config` says why, below, in the order it reads things in.
        environment = {}
    # Before anything is taken: a file taken from the entry is the entry's.
    in_its_file = _said_in_its_file(args)
    in_place: InPlace | None = None
    not_read: EntryNotRead | None = None
    try:
        in_place = entry_in_place(platform)
        if in_place is not None:
            args = taking_what_it_holds(args, in_place, {*environment, *in_its_file})
    except EntryNotRead as exc:
        # Not the end of the run by itself: one that says what it wants
        # for commands and for computer use sets the computer up again, as
        # the sentence for it says (switches_for_the_entry).
        in_place, not_read = None, exc
    except NotTakenOver as not_taken:
        for line in not_taken.lines:
            refuse(line)
        return None
    config = _config(args, refuse)
    if config is None:
        return None
    config_file = args.config if args.config is not None else install.default_config_path()
    notes = _what_the_service_will_not_get(args, config, environment, config_file, refuse)
    if notes is None:
        return None
    kept_before_start, kept_after_start = kept_as_they_stand(in_place, in_its_file)
    global_args = (*cli._service_global_args(args, environment), *kept_before_start)
    given = cli_switches(args)
    # What this terminal turns off: `config` has each setting as the
    # options, then the terminal, then the file give it. (Where an option
    # of this run names the setting, that is what `config` has, and the
    # option goes first in any case.)
    turned_off_here = {
        setting
        for setting, _name, _what in cli._SWITCHES
        if setting in environment and not getattr(config, setting)
    }

    # The switches this run and its terminal say nothing of.
    unsaid = [
        setting
        for setting, _name, _what in cli._SWITCHES
        if setting not in given and setting not in turned_off_here
    ]

    def held() -> dict[str, bool]:
        if not_read is not None:
            raise not_read
        return {} if in_place is None else cli._switches_given(in_place.options)

    def wanted(in_place_says: Callable[[], Mapping[str, bool]]) -> Entry:
        return wanted_entry(
            platform,
            args.config,
            global_args,
            start_args=switches_for_the_entry(given, turned_off_here, in_place_says),
            kept=kept_after_start,
            run=install.run_command,
        )

    try:
        entry = wanted(held)
        # By here the entry was read, or nothing was left to ask it.
        says = held() if not_read is None else {}
        still = without_what_its_file_turns_off(
            says, unsaid, in_its_file, lambda these: wanted(lambda: these)
        )
        if still != says:
            says = still
            entry = wanted(lambda: says)
        # Off stays off where the off was a line in a config file that the
        # new entry no longer names, as where it is a word in the entry.
        left_behind = off_by_a_file_left_behind(in_place, entry, unsaid)
        if left_behind:
            entry = wanted(lambda: {**says, **dict.fromkeys(left_behind, False)})
    except EntryNotRead as exc:
        refuse(says_entry_not_read(exc))
        return None
    except (ValidationError, ConfigFileError) as exc:
        # What the service gets is the config file and the entry's options,
        # and nothing of this terminal: a setting only the terminal has
        # made this run's own settings load.
        refuse(
            "Configuration error: AutoGPT started at login gets the config file and the "
            "options of this command, and nothing this terminal has set. With those alone "
            f"its settings can't be used ({_what_is_wrong_with(exc)}). Set what is missing in "
            f"{config_file}."
        )
        return None
    except ValueError:
        # A control character in a path or an address (install.render_template).
        refuse(
            "Configuration error: a path or an address this run was given holds a character "
            "that can't be written into the start-at-login entry."
        )
        return None
    for setting, name, _what in cli._SWITCHES:
        asked_for_here = setting in environment and setting not in turned_off_here
        if asked_for_here and setting in entry.without:
            # Said, and not done: only the option turns one on again. (An
            # option of this run that turns it off is in `turned_off_here`,
            # and one that asks for it leaves nothing off to say this of.)
            notes += says_stays_off(setting, typed_with(args, (f"--enable-{name}",))("connect"))
    return Ready(config, entry, notes, args)


def _what_is_wrong_with(exc: ValidationError | ValueError) -> str:
    """Why a set of settings can't be used, without the values: an address
    can hold a password."""
    if not isinstance(exc, ValidationError):
        return str(exc)
    return "; ".join(
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
        for error in exc.errors(include_input=False, include_context=False, include_url=False)
    )


def _quiet_the_request_log() -> None:
    """Keep the HTTP client's line for each request out of the terminal:
    what `connect` prints is read by a person, and that line names the
    address the sign-in is exchanged at. A log level below INFO, which
    somebody asked for, still shows it."""
    if logging.getLogger().getEffectiveLevel() >= logging.INFO:
        for name in ("httpx", "httpcore"):
            logging.getLogger(name).setLevel(logging.WARNING)


def typed_with(args: Any, switches: Sequence[str] = ()) -> Callable[[str], str]:
    """How a command of this program is typed in this terminal to reach the
    same AutoGPT: the options this run was given, and the program by its
    name where that name runs it here, else by its full path. Straight
    after a first install the name is on no PATH yet.

    `switches` are the options for commands and computer use that go with
    it (`--disable-shell`). They follow the two commands that start
    AutoGPT, `connect` and `start`, which are the two that take them: a
    command this prints must not turn on what the run it follows had off."""
    from . import cli

    program = _the_program_here()
    options: list[str] = []
    if args.config is not None:
        options += ["--config", str(args.config)]
    options += cli._service_global_args(args, {})
    # As the shell of this kind of computer takes it: `sh` on a Mac and on
    # Linux, and on Windows PowerShell, which is the shell the README has a
    # person there use (powershell_line). Not `cmd`: the two read a line
    # by different rules, and one line can't be right for both.
    windows = install._current_platform_for_install() == "windows"

    def typed(command: str) -> str:
        words = [*program, *options, command]
        if command in ("connect", "start"):
            words += switches
        return powershell_line(words) if windows else shlex.join(words)

    return typed


def _the_program_here() -> tuple[str, ...]:
    """The program as this terminal runs it: by its name where that name
    runs it here, else by its full path."""
    program = install.resolve_shim_command()
    found = shutil.which("autogpt-shim")
    if found and len(program) == 1 and _same_file(found, program[0]):
        return ("autogpt-shim",)
    return program


# What a word may hold for PowerShell to take it as it is, with no quotes:
# letters and digits of any alphabet, and what a path, an address and an
# option are made of. Anything else is one of the characters PowerShell
# reads as its own (a space, `&`, `;`, `|`, `,`, `$`, a backquote, a
# bracket, `@`, `#`, a quote) or is not known not to be.
_POWERSHELL_PLAIN = re.compile(r"[\w./\\:=+%~-]+")
# The characters PowerShell reads as a single quote: the plain one, and the
# four curled ones a word processor puts in its place.
_POWERSHELL_SINGLE_QUOTES = re.compile("['\u2018\u2019\u201a\u201b]")


def powershell_line(words: Sequence[str]) -> str:
    """`words` as one line for a person to paste into PowerShell, each of
    them read back as the one word it is.

    A word PowerShell would read as more than a word is in single quotes,
    inside which it reads nothing as its own, with each single quote of
    the word written twice. (Not double quotes, which the C runtime's
    rules give: inside them PowerShell fills in a `$`, and an `&` with no
    quotes at all ends the command.) A program whose path is in quotes is
    a string to PowerShell, and is run with the call operator before it."""

    def word(text: str) -> str:
        if _POWERSHELL_PLAIN.fullmatch(text):
            return text
        twice = _POWERSHELL_SINGLE_QUOTES.sub(lambda quote: quote.group() * 2, text)
        return f"'{twice}'"

    line = [word(text) for text in words]
    called = "& " if line and line[0] != words[0] else ""
    return called + " ".join(line)


def _same_file(one: str, other: str) -> bool:
    try:
        return os.path.samefile(one, other)
    except OSError:
        return False


def _config(args: Any, refuse: Callable[[str], None]) -> ShimConfig | None:
    """The settings `connect` goes by, or None once `refuse` was handed
    why they can't be used. An address the command line gave is named by
    its option, and never repeated: one with a password in it is not one
    to print."""
    from . import cli
    from .config import ConfigFileError

    try:
        config = cli._build_config(args)
    except ValidationError as exc:
        for error in exc.errors(include_input=False, include_context=False, include_url=False):
            setting = ".".join(str(part) for part in error["loc"])
            option = ADDRESS_OPTIONS.get(setting)
            if option is not None and getattr(args, setting, None) is not None:
                refuse(says_refused_address(option))
            else:
                refuse(f"Configuration error ({setting}): {error['msg']}")
        return None
    except ConfigFileError as exc:
        refuse(f"Configuration error: {exc}")
        return None
    if config.session_id and config.session_id.strip():
        # Its daemon keeps no state to wait on, and holds one chat's
        # connection, not the computer's.
        refuse(
            '"connect" is for this computer\'s own connection to AutoGPT, and a session_id is '
            "set (with --session-id, AUTOGPT_SHIM_SESSION_ID or in the config file), which "
            "ties it to one chat. Take it out, then run this again."
        )
        return None
    return config


class Terminal(enum.Enum):
    """What `connect` does about a setting that the environment of this
    terminal gives the program. AutoGPT started at login gets nothing of
    that environment."""

    CARRIED = "the entry is given it, as an option of the program"
    SWITCH = (
        "the entry is given it where it turns commands or computer use off; where it asks "
        "for one that is off, that is said, and only the option turns it on"
    )
    ONE_CHAT = "refused: it ties the connection to one chat, which `connect` is not for"
    ANOTHER_AUTOGPT = "refused: the service would look for another AutoGPT's sign-in"
    ANOTHER_FOLDER = "refused: the service would keep its state where this run does not look"
    NOTED = "noted: the service runs without it, and the config file can hold it"
    NOTED_NO_FILE = "noted: the service runs without it, and no config file holds it"
    THE_ENTRYS_OWN = "nothing: the entry sets it for the service itself"
    THE_INSTALLERS_WORD = (
        "nothing: no setting, but what the installer tells the run it starts (root_warning)"
    )


# One decision for each setting the program reads from its environment: the
# config's settings, by the variable that sets each, and the four it reads
# as they are. tests/test_connect.py walks the config's settings and the
# variables the program's source names, so that one added later is decided
# here before it can be forgotten.
#
# Refused is for a setting the two promises depend on: with it only in this
# terminal, the service would connect somewhere else, or say so somewhere
# this run does not read. Carried is `install`'s own list
# (cli._SERVICE_OPTIONS), which the same test holds this to. The two
# switches for commands and computer use (cli._SWITCHES) are carried too,
# as `install` carries them, where the terminal turns one off. A terminal
# that asks for one does not turn it on (switches_for_the_entry).
TERMINAL_SETTINGS: dict[str, Terminal] = {
    "AUTOGPT_SHIM_PLATFORM_URL": Terminal.CARRIED,
    "AUTOGPT_SHIM_PLATFORM_OAUTH_URL": Terminal.CARRIED,
    "AUTOGPT_SHIM_ALLOWED_ROOT": Terminal.CARRIED,
    "AUTOGPT_SHIM_SESSION_ID": Terminal.ONE_CHAT,
    "AUTOGPT_SHIM_PLATFORM_WS_URL": Terminal.ANOTHER_AUTOGPT,
    "AUTOGPT_SHIM_OAUTH_CLIENT_ID": Terminal.ANOTHER_AUTOGPT,
    "AUTOGPT_SHIM_FALLBACK_DIR": Terminal.ANOTHER_FOLDER,
    "AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE": Terminal.NOTED_NO_FILE,
    "AUTOGPT_SHIM_SUPERVISOR": Terminal.THE_ENTRYS_OWN,
    WARNED_OF_ROOT_BY: Terminal.THE_INSTALLERS_WORD,
    "AUTOGPT_SHIM_ENABLE_SHELL": Terminal.SWITCH,
    "AUTOGPT_SHIM_ENABLE_COMPUTER_USE": Terminal.SWITCH,
    "AUTOGPT_SHIM_ENABLE_LOCAL_LLM": Terminal.NOTED,
    "AUTOGPT_SHIM_ENABLE_HARDWARE": Terminal.NOTED,
    "AUTOGPT_SHIM_ENABLE_CLIPBOARD": Terminal.NOTED,
    "AUTOGPT_SHIM_ENABLE_CLIPBOARD_READ_FOREIGN": Terminal.NOTED,
    "AUTOGPT_SHIM_ENABLE_RECORDING": Terminal.NOTED,
    "AUTOGPT_SHIM_UPDATE_SOURCE": Terminal.NOTED,
    "AUTOGPT_SHIM_OAUTH_REDIRECT_PORT": Terminal.NOTED,
    "AUTOGPT_SHIM_MACHINE_ID": Terminal.NOTED,
    "AUTOGPT_SHIM_DISPLAY_NAME": Terminal.NOTED,
    "AUTOGPT_SHIM_AUDIT_LOG_PATH": Terminal.NOTED,
    "AUTOGPT_SHIM_MAX_CONCURRENT": Terminal.NOTED,
    "AUTOGPT_SHIM_MAX_CONCURRENT_COMMANDS": Terminal.NOTED,
    "AUTOGPT_SHIM_COMMAND_WAIT_SECONDS": Terminal.NOTED,
    "AUTOGPT_SHIM_MAX_CPU_PERCENT": Terminal.NOTED,
    "AUTOGPT_SHIM_COMMAND_TIMEOUT_SECONDS": Terminal.NOTED,
    "AUTOGPT_SHIM_MAX_FILE_SIZE_BYTES": Terminal.NOTED,
    "AUTOGPT_SHIM_MAX_COMMANDS_PER_MINUTE": Terminal.NOTED,
    "AUTOGPT_SHIM_MAX_SCREENSHOTS_PER_MINUTE": Terminal.NOTED,
    "AUTOGPT_SHIM_RECONNECT_BASE_DELAY": Terminal.NOTED,
    "AUTOGPT_SHIM_RECONNECT_MAX_DELAY": Terminal.NOTED,
    "AUTOGPT_SHIM_RECONNECT_UNANSWERED_MAX_DELAY": Terminal.NOTED,
    "AUTOGPT_SHIM_RECONNECT_JITTER_SECONDS": Terminal.NOTED,
    "AUTOGPT_SHIM_OLLAMA_URL": Terminal.NOTED,
    "AUTOGPT_SHIM_CUA_DRIVER_PATH": Terminal.NOTED,
    "AUTOGPT_SHIM_RECORDING_BUFFER_DIR": Terminal.NOTED,
    "AUTOGPT_SHIM_RECORDING_DEFAULT_INTERPRETATION_ROUTE": Terminal.NOTED,
    "AUTOGPT_SHIM_RECORDING_CHANNELS": Terminal.NOTED,
    "AUTOGPT_SHIM_RECORDING_RETENTION_LIMIT": Terminal.NOTED,
}
_NOT_THE_SERVICES = (
    "is set in this terminal, but AutoGPT started at login doesn't get this terminal's settings"
)


def _what_the_service_will_not_get(
    args: Any,
    config: ShimConfig,
    environment: dict[str, Any],
    config_file: Path,
    refuse: Callable[[str], None],
) -> list[str] | None:
    """The notes to give of the settings only this terminal has, or None
    once `refuse` was handed why this run can't go by one of them
    (TERMINAL_SETTINGS). AutoGPT started at login starts in another folder
    and without this terminal's environment. Asked before anything is
    done, so that a run that can't end well signs nobody in."""
    from .config import ShimConfig, environment_variable

    if (
        args.allowed_root is None
        and "allowed_root" not in environment
        and not config.allowed_root.is_absolute()
    ):
        refuse(
            f"Configuration error: allowed_root in {config_file} is {config.allowed_root}, "
            "a relative path, which AutoGPT started at login would take from the folder it "
            "starts in. Make it absolute there, or pass --allowed-root."
        )
        return None
    # The config's settings as the environment gives them, in whatever
    # letter case, and the variables the program reads as they are.
    of_the_config = {environment_variable(setting) for setting in ShimConfig.model_fields}
    here = {environment_variable(setting) for setting in environment}
    here |= {name for name in TERMINAL_SETTINGS if name not in of_the_config and name in os.environ}
    notes: list[str] = []
    refused = False
    for name in sorted(here):
        decision = TERMINAL_SETTINGS.get(name, Terminal.NOTED)
        if decision is Terminal.ANOTHER_AUTOGPT:
            refused = True
            refuse(
                f"Configuration error: {name} {_NOT_THE_SERVICES}, so it would look for "
                f"another AutoGPT's sign-in. Set it in {config_file} instead."
            )
        elif decision is Terminal.ANOTHER_FOLDER:
            refused = True
            refuse(
                f"Configuration error: {name} {_NOT_THE_SERVICES}, so it would keep what it "
                "says of itself in another folder than the one this run reads. Take it out "
                "of this terminal, then run this again."
            )
        elif decision is Terminal.NOTED:
            notes.append(f"Note: {name} {_NOT_THE_SERVICES}. Set it in {config_file} to keep it.")
        elif decision is Terminal.NOTED_NO_FILE:
            notes.append(f"Note: {name} {_NOT_THE_SERVICES}.")
    return None if refused else notes


def _kept_sign_in_of(config: ShimConfig, platform: str) -> Callable[[], bool]:
    def kept() -> bool:
        from .auth import KeychainTokenStore

        if as_root.has_no_keychain_on_a_mac(platform):
            # Root on a Mac, which has no keychain of its own there. Said
            # as any keychain that can't be reached, and before the
            # sign-in: macOS would ask for one on the screen once there is
            # a sign-in to keep, and wait on that for good.
            raise keyring.errors.NoKeyringError("root has no keychain on this Mac")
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
    file is to hold, what writes it, and what a daemon started from it
    says it was started as (local_state.name_of_a_start)."""

    path: Path
    text: str
    write: Callable[[], install.AutostartStatus]
    started_as: str
    # The sign-in a daemon started from it uses (local_state.name_of_a_sign_in).
    signs_in_as: str = ""
    # The options its `start` has for commands and computer use
    # (`--disable-shell`), and which of the two a daemon started from it
    # runs without, by the settings' names: what those options turn off,
    # or the config file it names does.
    start_args: tuple[str, ...] = ()
    without: tuple[str, ...] = ()

    @property
    def as_wanted(self) -> bool:
        """Whether the file holds it. That says what a login would start,
        and no more: not that the service manager has read it, nor that
        what runs was started from it."""
        try:
            return self.path.read_text(encoding="utf-8") == self.text
        except (OSError, ValueError):
            return False

    def held(self) -> bytes | None:
        """What the file holds now, or None where there is none. Raises
        OSError where one is there and can't be read."""
        try:
            return self.path.read_bytes()
        except FileNotFoundError:
            return None

    def put_back(self, before: bytes | None) -> bool:
        """Leave the file as it was before this run wrote it: gone, or
        holding `before`. Returns whether it is."""
        try:
            if before is None:
                self.path.unlink(missing_ok=True)
            else:
                self.path.write_bytes(before)
        except OSError:
            return False
        return True


def what_a_start_comes_to(arguments: Sequence[str]) -> ShimConfig:
    """The settings of a daemon that a service manager starts with these
    arguments: the config file they name, or the one at the default place,
    and the options among them. Nothing of this process's environment,
    which such a daemon doesn't get. Raises what a config that can't be
    loaded raises (pydantic's ValidationError, config.ConfigFileError)."""
    from . import cli

    parsed = cli._build_parser().parse_args(list(arguments))
    return cli._build_config(parsed, environment=False)


def wanted_entry(
    platform: str,
    config_path: Path | None,
    global_args: tuple[str, ...],
    *,
    run: install.CommandRunner,
    home: Path | None = None,
    comes_to: Callable[[Sequence[str]], ShimConfig] = what_a_start_comes_to,
    start_args: tuple[str, ...] = (),
    kept: tuple[str, ...] = (),
) -> Entry:
    """The entry `install` would write for these options, and the names a
    daemon started from it gives its start and its sign-in. They are made
    from what such a daemon comes to (`comes_to`, handed the entry's own
    arguments): the settings the service will load, and not this run's
    own, which may hold what only this terminal has set. `start_args` are
    the options its `start` gets for commands and computer use
    (switches_for_the_entry), and `kept` the ones after them that the
    entry in place held and no option of `connect` sets
    (kept_as_they_stand)."""
    from . import cli

    template = "launchd.plist.template" if platform == "darwin" else "systemd.service.template"
    after_start = (*start_args, *kept)
    context = install.build_context(config_path, global_args=global_args, start_args=after_start)
    arguments = context.start_argv[len(context.shim_command) :]
    service = comes_to(arguments)

    def write() -> install.AutostartStatus:
        return install.install_autostart(
            config_path=config_path,
            home=home,
            platform_name=platform,
            global_args=global_args,
            start_args=after_start,
            run=run,
        )

    return Entry(
        path=install.target_path_for(platform, home),
        text=install.render_template(template, context),
        write=write,
        started_as=local_state.name_of_a_start(service, arguments),
        signs_in_as=local_state.name_of_a_sign_in(service),
        start_args=start_args,
        without=tuple(
            setting for setting, _name, _what in cli._SWITCHES if not getattr(service, setting)
        ),
    )


# ── What the entry in place holds, which a run takes over ────────────────────


class Held(enum.Enum):
    """What `connect` does about an option that the start-at-login entry
    in place holds and this run did not give."""

    TAKEN = "taken as this run's own, for everything the run then does"
    ADDRESS = (
        "taken as this run's own, the two together, where this run's options, its terminal "
        "and the config file it names give neither. A run that gives one gets nothing of the "
        "entry's: that is how a computer is moved to another AutoGPT on purpose"
    )
    SWITCH = (
        "one that is off stays off, and one that was asked for stays asked for, through any "
        "run that does not name it (switches_for_the_entry). A config file the run names "
        "that turns one off is the run's word, as its terminal's is: the entry's ask is not "
        "put over it (without_what_its_file_turns_off)"
    )
    KEPT = (
        "written into the new entry as the entry in place has it, unless the config file "
        "the run names sets the same thing: `connect` has no option that sets it for the "
        "service"
    )
    LEFT_OUT = (
        "left out of the new entry. `install` writes it for the Windows task alone, which "
        "nothing starts again: systemd and launchd start the service again themselves. "
        "Under it the process the service manager runs is not the daemon but its parent, "
        "and the daemon is started without the word, so `connect` took the service's own "
        "daemon for one started by hand, and started the service again, at every run. "
        "Nothing a chat may do goes with it"
    )
    ONE_CHAT = "refused: the entry is for one chat, which `connect` is not for"


# One decision for each option an entry's command can hold: every option
# the program takes before its command, and every one `start` takes after
# it, by the name the command line reads it under. `install` writes only
# some of them (cli._SERVICE_OPTIONS, and the switches), and a person can
# write any of them into the entry by hand. tests/test_connect.py walks
# the command line's own options, so that one added later is decided here
# before a run can drop it without a word.
ENTRY_OPTIONS: dict[str, Held] = {
    "config": Held.TAKEN,
    "allowed_root": Held.TAKEN,
    "platform_url": Held.ADDRESS,
    "platform_oauth_url": Held.ADDRESS,
    "session_id": Held.ONE_CHAT,
    "log_level": Held.KEPT,
    "disable_shell": Held.SWITCH,
    "enable_shell": Held.SWITCH,
    "disable_computer_use": Held.SWITCH,
    "enable_computer_use": Held.SWITCH,
    "enable_clipboard": Held.KEPT,
    "enable_clipboard_read_foreign": Held.KEPT,
    "enable_recording": Held.KEPT,
    "supervise": Held.LEFT_OUT,
}
# The kept ones, as the word an entry holds each in: before `start` with
# what it is set to, and after it by itself.
_KEPT_BEFORE_START = {"log_level": "--log-level"}
_KEPT_AFTER_START = {
    "enable_clipboard": "--enable-clipboard",
    "enable_clipboard_read_foreign": "--enable-clipboard-read-foreign",
    "enable_recording": "--enable-recording",
}


@dataclass(frozen=True)
class InPlace:
    """The start-at-login entry that is in place: its file, what its
    command gives the program, and that as the command line reads it."""

    where: Path
    arguments: tuple[str, ...]
    options: Any


class NotTakenOver(Exception):
    """What the entry in place holds can't be taken as this run's own, and
    can't be left out either. `lines` is what the run ends with."""

    def __init__(self, lines: Sequence[str]) -> None:
        super().__init__(lines[0])
        self.lines = tuple(lines)


def entry_in_place(platform: str, home: Path | None = None) -> InPlace | None:
    """The start-at-login entry that is in place, or None where there is
    none. On a Mac that has none under this version's name it is an
    earlier version's, if one is there: this version's takes its place,
    and what it holds is taken over as this version's own would be
    (install.autostart_command).

    Raises EntryNotRead where the entry can't be read. That is not an
    entry that holds nothing: taken for one, a run would turn back on
    what a person turned off."""
    from . import cli

    try:
        found = install.autostart_command(home=home, platform_name=platform)
    except ValueError as exc:
        raise EntryNotRead(str(exc)) from exc
    if found is None:
        return None
    where, arguments = found
    try:
        # argparse says why on the other stream, and ends the program; for
        # `--help` it prints the whole of its help on this one first.
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            options = cli._build_parser().parse_args(arguments)
    except SystemExit as exc:
        raise EntryNotRead(
            f"{where} starts AutoGPT with options this version does not know"
        ) from exc
    if options.command != "start":
        raise EntryNotRead(f"{where} does not start AutoGPT as this version would")
    return InPlace(where=where, arguments=tuple(arguments), options=options)


def _said_in_its_file(args: Any) -> frozenset[str]:
    """The settings this run gives by the config file it names with
    `--config`, by name: the ones that file sets. None where the run names
    no file. A file it takes from the entry in place is not asked here: it
    is the entry's own, and the entry's options outrank it.

    A setting here is the run's own word, as an option of its or a setting
    of its terminal is. A word of the entry's for the same thing, written
    into the new entry, would be an option of the service's and outrank
    the file: the run would go by the entry where it named a file that
    says otherwise (`revoke --config <file>` names the file's AutoGPT, and
    prints `connect` with that file and no address)."""
    from .config import ConfigFileError, ShimConfig, file_settings

    if args.config is None:
        return frozenset()
    try:
        in_the_file = file_settings(args.config)
    except ConfigFileError:
        # `_config` says why, when the run comes to load it.
        return frozenset()
    # A name in the file that is no setting sets nothing: the program
    # passes it over, and so it stands for nothing the run said.
    return frozenset(in_the_file) & frozenset(ShimConfig.model_fields)


def taking_what_it_holds(args: Any, in_place: InPlace, said: Collection[str]) -> Any:
    """This run's options, with each one that the entry in place holds and
    the run did not give (Held.TAKEN, Held.ADDRESS). `args` is left as it
    is. `said` are the settings the run gives without an option: the ones
    its terminal gives the program, which the entry is given as options
    where `install` gives them (Terminal.CARRIED), and the ones the config
    file it names sets (_said_in_its_file). They are the run's own as well.

    The config file comes first. A run that names none, as the setup
    card's command does, would otherwise write an entry without the file
    the one in place names, and whatever that file turned off would be on
    at the next start.

    Raises NotTakenOver where taking it over is not sound: the entry is
    for one chat, or the config file it names is not there or can't be
    opened. Raises EntryNotRead for a path that is not a whole one, which
    `install` never writes: the service takes it from the folder it
    starts in, and this run would take it from another."""
    held = in_place.options
    one_chat = getattr(held, "session_id", None)
    if one_chat and one_chat.strip():
        raise NotTakenOver(says_entry_is_for_one_chat())
    taken = copy.copy(args)
    for option, setting in (("--config", "config"), ("--allowed-root", "allowed_root")):
        named = getattr(held, setting)
        if named is not None and not named.is_absolute():
            raise EntryNotRead(
                f"{in_place.where} is not as `autogpt-shim install` writes it: its {option} "
                "is not a whole path"
            )
    if args.config is None and held.config is not None:
        problem = _why_not_opened(held.config)
        if problem is not None:
            raise NotTakenOver(says_entrys_file_not_used(problem))
        # The file at the default place is the one a run reads anyway, and
        # the entry it writes names it (install.build_context): it is left
        # unsaid, so the commands this run prints are as short as they were.
        if held.config != install.default_config_path():
            taken.config = held.config
    if args.allowed_root is None and "allowed_root" not in said and held.allowed_root is not None:
        taken.allowed_root = held.allowed_root
    if all(getattr(args, address) is None and address not in said for address in ADDRESS_OPTIONS):
        for address in ADDRESS_OPTIONS:
            setattr(taken, address, getattr(held, address))
    return taken


def _why_not_opened(file: Path) -> str | None:
    """Why a config file can't be used as it stands on the disk, for the
    sentence that says so (says_entrys_file_not_used), or None. What is
    wrong inside a file that opens is said as it is for any config file."""
    try:
        with open(file, "rb"):
            return None
    except FileNotFoundError:
        return f"is not there ({file})"
    except OSError as exc:
        return f"can't be opened ({file}: {exc.strerror or exc})"


def kept_as_they_stand(
    in_place: InPlace | None, in_its_file: Collection[str] = ()
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The words of the entry in place that the new entry holds as that
    one did (Held.KEPT): the ones before `start`, and the ones after it.
    No command this prints has them: each sets how the service runs, or
    turns something on, so a start by hand without one turns on nothing
    that the entry holds off.

    Not one after `start` for a setting that the config file this run
    names sets too (`in_its_file`): there the file is the run's word, and
    the entry's, written over it, would turn on what the file has off.
    (No config file sets what the ones before `start` do.)"""
    if in_place is None:
        return (), ()
    from . import cli

    held = in_place.options
    parser = cli._build_parser()
    before: list[str] = []
    for setting, option in _KEPT_BEFORE_START.items():
        value = getattr(held, setting)
        if value != parser.get_default(setting):
            before += [option, str(value)]
    after = [
        option
        for setting, option in _KEPT_AFTER_START.items()
        if getattr(held, setting) and setting not in in_its_file
    ]
    return tuple(before), tuple(after)


def without_what_its_file_turns_off(
    says: Mapping[str, bool],
    unsaid: Collection[str],
    in_its_file: Collection[str],
    wanted: Callable[[Mapping[str, bool]], Entry],
) -> dict[str, bool]:
    """What the entry in place says of commands and computer use (`says`),
    without each ask of it (`--enable-…`) for a switch that the config
    file this run names turns off.

    Such a file is the run's word, as its terminal's setting is: one that
    turns a switch off does, and one that asks for it does not, since only
    the option turns one on. The entry's ask, carried into the new entry,
    would outrank the file and turn on what the run's own file has off.
    Nothing is written in its place: the entry names the file, which holds
    the off for as long as it has the line.

    Asked only for a switch the run and its terminal leave `unsaid` and
    that file sets (`in_its_file`). Whether the file turns it off is read
    from what a start comes to without the ask (`wanted`, which makes the
    entry for what an entry in place says), as the service will read it."""
    asked = [setting for setting in unsaid if says.get(setting) and setting in in_its_file]
    if not asked:
        return dict(says)
    without_them = {setting: word for setting, word in says.items() if setting not in asked}
    off = wanted(without_them).without
    return {
        setting: word for setting, word in says.items() if not (setting in asked and setting in off)
    }


def off_by_a_file_left_behind(
    in_place: InPlace | None, entry: Entry, unsaid: Sequence[str]
) -> list[str]:
    """Of commands and computer use, the ones that a daemon started from
    the entry in place runs without and one started from `entry` would
    run with, among those this run and its terminal leave `unsaid`.

    A word of the entry in place that turns one off is in `entry` by now
    (switches_for_the_entry). This is for a line in a config file: the
    entry in place names one file, or none and so the one at the default
    place, and `entry` names another, which this run gave. What the first
    file turned off is to stay off, as a word does.

    Raises EntryNotRead where what the entry in place comes to can't be
    worked out (the file it names has gone) and one of them would come on."""
    would_be_on = [setting for setting in unsaid if setting not in entry.without]
    if in_place is None or not would_be_on:
        return []
    try:
        before = what_a_start_comes_to(in_place.arguments)
    except (ValidationError, ValueError) as exc:
        # config.ConfigFileError is a ValueError.
        raise EntryNotRead(
            f"{in_place.where} starts AutoGPT with settings that can't be used "
            f"({_what_is_wrong_with(exc)})",
            would_be_on,
        ) from exc
    return [setting for setting in would_be_on if not getattr(before, setting)]


def says_entry_is_for_one_chat() -> list[str]:
    """What `connect` ends with where the entry in place is for one chat."""
    return [
        "AutoGPT's start-at-login entry on this computer is for one chat (it has a "
        '--session-id), and "connect" is for this computer\'s own connection to AutoGPT. '
        'Nothing was changed. Take the entry away with this, then run "connect" again:',
        f"  {_typed_alone('uninstall')}",
    ]


def says_entrys_file_not_used(problem: str) -> list[str]:
    """What `connect` ends with where the entry in place names a config
    file that is not there or can't be opened, and the run names none."""
    return [
        f"AutoGPT's start-at-login entry on this computer names a config file that {problem}. "
        "So what that file turned off is not known, and nothing was changed. Put that right, "
        'or take the entry away with this, then run "connect" again:',
        f"  {_typed_alone('uninstall')}",
    ]


def _typed_alone(command: str) -> str:
    """How a command of this program that takes no option of the run is
    typed in this terminal (`uninstall`)."""
    return shlex.join([*_the_program_here(), command])


# ── Commands and computer use, which stay off once turned off ────────────────


class EntryNotRead(Exception):
    """The start-at-login entry in place can't be read, and this run would
    go by what it says of commands or computer use. `why` is what could
    not be read of it, and `unsaid` the settings this run names by no
    option of its own."""

    def __init__(self, why: str, unsaid: Sequence[str] = ()) -> None:
        super().__init__(why)
        self.why = why
        self.unsaid = tuple(unsaid)


def cli_switches(args: Any) -> dict[str, bool]:
    """What this run's own options say of commands and computer use, by
    setting (cli._switches_given): nothing for one they don't name."""
    from . import cli

    return cli._switches_given(args)


def _as_options(switches: Mapping[str, bool]) -> tuple[str, ...]:
    from . import cli

    return tuple(
        f"--{'enable' if switches[setting] else 'disable'}-{name}"
        for setting, name, _what in cli._SWITCHES
        if setting in switches
    )


def switches_for_the_entry(
    given: Mapping[str, bool],
    turned_off_here: Collection[str],
    held: Callable[[], Mapping[str, bool]],
) -> tuple[str, ...]:
    """The options the entry's `start` gets for commands and computer use.

    For each of the two, the first of these that says anything:

    1. an option of this run: `--disable-…`, or `--enable-…` (`given`);
    2. this terminal's own setting, where it turns the one off
       (`turned_off_here`): AutoGPT started at login never sees the
       terminal, so the entry is given it, as `install` gives it;
    3. the entry that is in place (`held`): one it turns off stays off,
       and one it asks for stays asked for.

    With none of them the entry says nothing of it, and the config file
    decides, as it does for `start`.

    So a switch that is off stays off through any run that does not name
    it, which the setup card's command, pasted again to update, is. Only
    `--enable-…` turns one on again. A terminal that asks for one
    (AUTOGPT_SHIM_ENABLE_SHELL=true) does not: such a variable is as often
    left over in a shell's profile as meant, and written into the entry it
    would outrank an "off" the config file holds, now or later. This is
    where `connect` differs from `install`, which writes the entry from
    what it is given each time and reads nothing of what was there.

    `held` is asked only where this run and its terminal leave a switch
    unsaid, and once. It raises EntryNotRead where the entry can't be
    read, which this passes on with the settings that were left unsaid."""
    from . import cli

    decided: dict[str, bool] = {}
    unsaid: list[str] = []
    for setting, _name, _what in cli._SWITCHES:
        if setting in given:
            decided[setting] = given[setting]
        elif setting in turned_off_here:
            decided[setting] = False
        else:
            unsaid.append(setting)
    if unsaid:
        try:
            in_place = held()
        except EntryNotRead as not_read:
            raise EntryNotRead(not_read.why, unsaid) from not_read
        decided.update({setting: in_place[setting] for setting in unsaid if setting in in_place})
    return _as_options(decided)


def _named(settings: Sequence[str]) -> list[str]:
    """What a sentence calls each of the settings (what_is_on)."""
    from . import what_is_on

    names = {"enable_shell": what_is_on.COMMANDS, "enable_computer_use": what_is_on.COMPUTER_USE}
    return [names[setting] for setting in settings]


def says_entry_not_read(not_read: EntryNotRead) -> str:
    """What `connect` ends with where the entry in place can't be read
    and the run does not say, for each of commands and computer use,
    whether it is to be on."""
    from . import cli

    options = [
        f"--disable-{name} or --enable-{name}"
        for setting, name, _what in cli._SWITCHES
        if setting in not_read.unsaid
    ]
    names = _named(not_read.unsaid)
    was = "was" if len(names) == 1 and names[0].endswith("use") else "were"
    return (
        f"AutoGPT's start-at-login entry on this computer can't be read: {not_read.why}. So "
        f"whether {' or '.join(names)} {was} turned off in it is not known, and nothing was "
        f"changed. To set it up again, run this with {', and with '.join(options)}."
    )


def says_stays_off(setting: str, command: str) -> list[str]:
    """The note for a terminal that asks for commands or computer use
    (AUTOGPT_SHIM_ENABLE_SHELL=true) on a computer that has it off, in the
    entry or in the config file: it stays off, and `command` is what
    turns it on."""
    from .config import environment_variable

    (name,) = _named([setting])
    is_, it = ("is", "it") if name.endswith("use") else ("are", "them")
    return [
        f"Note: {environment_variable(setting)} is set in this terminal, but {name} {is_} off "
        f"for AutoGPT on this computer, and a setting of this terminal does not turn {it} "
        f"on. To turn {it} on, run:",
        f"  {command}",
    ]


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
    """What the service manager says of AutoGPT's service, as it is now."""

    # Whether it could be asked at all.
    reachable: bool
    # Whether it starts the service at each login as things stand. systemd:
    # the unit is enabled, and read as its file is now. launchd: the job is
    # not turned off, and no entry of an earlier version starts beside it.
    # None where that could not be asked: neither yes nor no, and said as
    # neither.
    at_login: bool | None = False
    # Why not, or why it could not be asked, in words for a person.
    not_at_login: str = ""
    # The process it runs the service as now, or None where it runs none.
    # Only that process is the service manager's own: a daemon that says
    # it is connected as another process was started by hand.
    pid: int | None = None
    # launchd: loaded in the account's login session, the one at the Mac's
    # screen, and loaded in its background session, where one loaded over
    # SSH lands, with no keychain and no screen. The second is None where
    # launchd gave no answer for it: not known to be there, and not known
    # not to be.
    loaded: bool = False
    elsewhere: bool | None = False
    # The service manager's own words, where it couldn't be asked: at
    # all, or (launchd) for the background session.
    said: str = ""


# Why launchd could not start the service now, where the reason is that
# nobody is logged in at the Mac's screen: the entry is written, and
# launchd loads it at that login.
NO_LOGIN_AT_THE_SCREEN = "no login at the screen"


class Systemd:
    """systemd's manager for the account (`systemctl --user`)."""

    unit = install.SYSTEMD_UNIT_NAME

    def __init__(self, computer: Computer, entry: Entry, home: Path | None = None) -> None:
        self._run = computer.run

    def look(self) -> Service:
        """What systemd says of the unit, in one answer: whether it is
        enabled, whether it has read the unit's file as it is now, and the
        process it runs it as."""
        asked = self._run(
            [
                "systemctl",
                "--user",
                "show",
                "--property=ActiveState,UnitFileState,NeedDaemonReload,MainPID",
                self.unit,
            ],
            ASK_SECONDS,
        )
        if not asked.succeeded:
            return Service(reachable=False, said=asked.said())
        says = dict(line.split("=", 1) for line in asked.output.splitlines() if "=" in line.strip())
        if "ActiveState" not in says:
            return Service(
                reachable=False,
                said="`systemctl --user show` didn't say whether AutoGPT is running",
            )
        running = says["ActiveState"].strip() not in install._SYSTEMD_NOT_RUNNING
        process = says.get("MainPID", "").strip()
        at_login: bool | None
        if "UnitFileState" not in says or "NeedDaemonReload" not in says:
            # It answered, and without one of the two: neither a yes nor
            # a no. (It gives both for any unit, one it has never heard
            # of included.)
            at_login = None
            not_at_login = (
                "systemd did not say whether it has the unit turned on and read as its file "
                "is now."
            )
        elif says["UnitFileState"].strip() != "enabled":
            at_login, not_at_login = False, "systemd does not have it turned on."
        elif says["NeedDaemonReload"].strip() != "no":
            at_login, not_at_login = False, "systemd has not read its entry as it is now."
        else:
            at_login, not_at_login = True, ""
        return Service(
            reachable=True,
            at_login=at_login,
            not_at_login=not_at_login,
            pid=int(process) if running and process.isdigit() and int(process) > 0 else None,
            loaded=True,
        )

    def not_answered(self, seen: Service) -> str | None:
        """What the service manager did not answer that a start can't go
        on without (Launchd), or None. Nothing, here: systemd's one
        answer is had or the service is out of reach."""
        return None

    def would_stop_what_runs(self) -> str | None:
        """Why writing the entry would stop an AutoGPT that runs with
        nothing to take its place (Launchd), or None. Never, here:
        nothing is stopped until systemd is told to start it again."""
        return None

    def start(self, seen: Service) -> str | None:
        """Have systemd read the entry, start the service at each login,
        and start it now, in place of whatever it runs. All three, each
        time: none of them is skipped for what a file or an earlier run
        suggests was done, and each can be done again. Returns why it
        didn't, or None."""
        for told in install.systemd_activate_steps(self.unit):
            seconds, did_not = self._STEPS[told[0]]
            done = self._run(["systemctl", "--user", *told], seconds)
            if not done.succeeded:
                return f"{did_not}. It said: {done.said()}"
        return None

    # For each step systemd is told (install.SYSTEMD_ACTIVATE_STEPS, which
    # is also what `install` prints): how long it is given, and what is said
    # where it fails.
    _STEPS: ClassVar[dict[str, tuple[float, str]]] = {
        "daemon-reload": (ASK_SECONDS, "systemd did not read the new entry"),
        "enable": (START_SECONDS, "systemd did not turn it on"),
        "restart": (START_AGAIN_SECONDS, "systemd did not start it"),
    }


class Launchd:
    """launchd, for the account's login session (`gui/<uid>`): the one at
    the Mac's screen, which has the keychain and the screen. A LaunchAgent
    in ~/Library/LaunchAgents is loaded there at every such login, unless
    it was turned off, so the entry's file is what sets AutoGPT to start
    at login; loading it now is what starts it without one.

    launchd runs a job as it was loaded, whatever its file says since. So
    a job is never started as it stands: it is let go of and loaded again
    from the file."""

    label = install.LAUNCHD_LABEL
    # The label an earlier version's LaunchAgent has.
    former_label = install.FORMER_LAUNCHD_LABEL

    def __init__(self, computer: Computer, entry: Entry, home: Path | None = None) -> None:
        self._run = computer.run
        self._uid = computer.uid
        self._entry = entry
        self._home = home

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
        at_login: bool | None = True
        not_at_login = ""
        off, said = self._turned_off()
        if off is None:
            at_login = None
            not_at_login = f"launchd did not say whether it was told to keep it off ({said})."
        elif off:
            at_login = False
            not_at_login = "launchd was told to keep it off."
        elif self._former_entry().is_file():
            at_login = False
            not_at_login = "an entry of an earlier version of AutoGPT is still in place."
        runs = here if here.succeeded else elsewhere
        return Service(
            reachable=True,
            at_login=at_login,
            not_at_login=not_at_login,
            pid=_process_of(runs.output) if runs.succeeded else None,
            loaded=here.succeeded,
            # An answer either way is an answer (launchctl ends with an
            # error of its own for a job it does not have). None is not.
            elsewhere=None if elsewhere.failure is not None else elsewhere.succeeded,
            said=elsewhere.failure or "",
        )

    def _turned_off(self) -> tuple[bool | None, str]:
        """Whether the job is turned off, as `launchctl disable` and
        `unload -w` leave it: launchd then loads it at no login, and goes
        on running one that was loaded before. None, with what launchctl
        said, where launchd's list of what it keeps off was not had: it
        gave no answer, or there is no login session to ask it of (nobody
        is logged in at the screen). That is not "on". A list that was
        had and does not name the job is: on is what a job is until
        launchd is told otherwise."""
        listed = self._run(["launchctl", "print-disabled", self._session], ASK_SECONDS)
        if not listed.succeeded:
            return None, listed.said()
        said = re.search(rf'"{re.escape(self.label)}"\s*=>\s*(\w+)', listed.output)
        # "disabled" in the list as it is written now, "true" as it was.
        return said is not None and said.group(1) in ("disabled", "true"), ""

    def _former_entry(self) -> Path:
        home = self._home or Path.home()
        return home / "Library" / "LaunchAgents" / f"{self.former_label}.plist"

    def not_answered(self, seen: Service) -> str | None:
        """Why a start can't go on, in words for a person, where launchd
        gave no answer for the job in the background session; or None.
        Whether a second one is loaded there is then not known. Letting
        go of the one at the screen and loading it again would leave
        that unknown, and the stop of both (install._stop_launchd) gives
        up half way where launchd does not answer.

        Asked before the entry is written as well as before anything is
        loaded: the write takes an earlier version's agent away, and a
        start that stopped here after it left the Mac with neither."""
        if seen.elsewhere is not None:
            return None
        return (
            "launchd could not be asked whether it has it loaded in the background session "
            f"as well ({seen.said})."
        )

    def would_stop_what_runs(self) -> str | None:
        """Why writing the entry now would stop an AutoGPT that runs with
        nothing to take its place, in words for a person, or None.
        `install` takes an earlier version's LaunchAgent away as it
        writes this one's (install._forget_former_launchagent): it
        unloads it, wherever it is loaded. With nobody logged in at the
        Mac's screen this one is loaded nowhere until somebody is, and
        the earlier one, loaded in the background session as over SSH, is
        then all that runs. Where launchd gives no answer for the login
        session, that somebody is logged in there is not known either."""
        session = self._run(["launchctl", "print", self._session], ASK_SECONDS)
        if session.succeeded:
            return None
        earlier = self._run(
            ["launchctl", "print", f"user/{self._uid}/{self.former_label}"], ASK_SECONDS
        )
        if earlier.failure is not None:
            # No answer: that none runs there is not known either.
            nobody = (
                "Nobody is logged in at this Mac's screen as you, which is where this version "
                "of AutoGPT starts"
                if session.failure is None
                else "launchd could not be asked whether you are logged in at this Mac's "
                f"screen, which is where this version of AutoGPT starts ({session.failure})"
            )
            return (
                f"{nobody}, and launchd could not be asked whether an earlier version runs in "
                f"the background ({earlier.failure}). Nothing was changed, so that one that "
                "runs is not stopped. Run this again:"
            )
        if not earlier.succeeded:
            return None
        if session.failure is not None:
            return (
                "An earlier version of AutoGPT is running on this Mac, and was left as it is. "
                "This version starts where you are logged in at the Mac's screen, and launchd "
                f"could not be asked whether you are ({session.failure}), so nothing was put "
                "in the earlier one's place. Run this again:"
            )
        return SAYS_AN_EARLIER_VERSION_WAS_LEFT

    def start(self, seen: Service) -> str | None:
        """Have launchd load the entry as it is on disk in the login
        session, which starts it, in place of whatever it has loaded.
        Returns why it didn't, or None."""
        # Before anything is let go of. With nobody logged in at the
        # screen there is no session to load it in, and a job that runs in
        # the background session is then all that connects this Mac.
        session = self._run(["launchctl", "print", self._session], ASK_SECONDS)
        if session.failure is not None:
            # No answer is not a yes: nothing is let go of on it.
            return f"launchd could not be asked for the login session ({session.failure})."
        if not session.succeeded:
            return NO_LOGIN_AT_THE_SCREEN
        # Nothing is let go of where the background session was not
        # answered for. Asked before the entry is written too (_start):
        # this is for an entry that needed no write, and for an answer
        # that was lost since.
        not_answered = self.not_answered(seen)
        if not_answered is not None:
            return not_answered
        if not self._former_entry().is_file():
            # With no entry of the earlier label in place, what takes one
            # away below (install._forget_former_launchagent) reads no
            # answer from launchd as no such job. One can be loaded from
            # a file that has gone since, so launchd is asked here, and
            # no answer is said as that.
            for where in (self._session, f"user/{self._uid}"):
                earlier = self._run(
                    ["launchctl", "print", f"{where}/{self.former_label}"], ASK_SECONDS
                )
                if earlier.failure is not None:
                    return (
                        "launchd could not be asked whether an earlier version of AutoGPT is "
                        f"loaded ({earlier.failure})."
                    )
        # An entry of the earlier label would start a second one beside
        # this at each login. `install` takes it away when it writes the
        # entry, and only then: here it is looked for at every start.
        former = install._forget_former_launchagent(
            self._home, self._run, label=self.former_label, uid=self._uid
        )
        left = says_what_is_left_of_an_earlier_version(former.stuck, former.entry_problem)
        if left is not None:
            return left
        if seen.loaded or seen.elsewhere:
            let_go = install._stop_launchd(self._run, label=self.label, uid=self._uid)
            if let_go.problem is not None:
                return f"launchd did not let go of the one it had loaded: {let_go.problem}"
        # One that was turned off is loaded at no login until it is turned
        # on, and is not loaded now.
        on = self._run(["launchctl", "enable", self._service], ASK_SECONDS)
        if not on.succeeded:
            return f"launchd did not turn it on. It said: {on.said()}"
        took = self._run(
            ["launchctl", "bootstrap", self._session, str(self._entry.path)], START_SECONDS
        )
        return None if took.succeeded else f"launchd said: {took.said()}"


def says_no_port_is_free(first: int, last: int) -> str:
    """What is said where the sign-in found none of its ports free: the
    ports it tried, which begin at the one the settings name
    (`oauth_redirect_port`) and are that one alone where it is outside
    the ones AutoGPT lets a sign-in come back to."""
    if first == last:
        return f"The sign-in comes back to port {first} on this computer, and it is in use."
    return (
        f"The sign-in comes back to one of the ports {first} to {last} on this computer, "
        "and every one of them is in use."
    )


def runs_and_is_on(
    platform: str, *, run: install.CommandRunner, uid: int, home: Path | None = None
) -> tuple[bool, bool]:
    """What the service manager says of AutoGPT, now, from one look: that
    it runs it, and that it also starts it at each login. False for either
    where it says otherwise, and where it could not be asked.

    Both are for `status`: a service that runs, whose daemon has said
    nothing, is not "not running", and one that is on is not offered the
    step that turns it on."""

    def never() -> install.AutostartStatus:
        raise AssertionError("the service manager is only asked here")

    entry = Entry(path=install.target_path_for(platform, home), text="", write=never, started_as="")
    computer = Computer(platform=platform, run=run, say=lambda _line: None, uid=uid)
    manager = Launchd if platform == "darwin" else Systemd
    seen = manager(computer, entry, home).look()
    runs = seen.reachable and seen.pid is not None
    return runs, (runs and seen.at_login is True and seen.loaded and seen.elsewhere is False)


def says_what_is_left_of_an_earlier_version(
    stuck: install.ServiceStop | None, entry_problem: str | None
) -> str | None:
    """Why this entry is not loaded, where a LaunchAgent under the label
    an earlier version used could not be taken away
    (install._forget_former_launchagent): the two would start for one
    computer, and AutoGPT keeps one connection for each. None where
    nothing is left of it."""
    if stuck is not None:
        return (
            "an earlier version of AutoGPT that starts at login may still be running, and "
            f"the two would run together: {stuck.problem}. Stop it with: {stuck.stop_command}"
        )
    if entry_problem is not None:
        return (
            "the entry of an earlier version of AutoGPT could not be removed, and it would "
            f"start a second one at each login: {entry_problem}"
        )
    return None


def _process_of(printed: str) -> int | None:
    """The process a job runs as, from what `launchctl print` says of it:
    a line `pid = <number>`, which a job that is not running does not have."""
    said = re.search(r"^\s*pid = (\d+)\s*$", printed, re.MULTILINE)
    return int(said.group(1)) if said is not None else None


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
        # How a command of the program is typed here (typed_with).
        typed: Callable[[str], str],
        # Where the service's daemon logs.
        log: Path,
        notes: tuple[str, ...] = (),
        # The account's home folder, where it is not the one of whoever
        # runs this (the tests).
        home: Path | None = None,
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
        self._service: Systemd | Launchd = manager(computer, entry, home)
        # Whether AutoGPT is set to start at login, as the service manager
        # last said (None where it could not be asked), and whether the
        # daemon last said it is connected: what a run that stops short
        # says of the computer.
        self._at_login: bool | None = False
        self._connected = False

    def run(self) -> int:
        say = self.computer.say
        for note in self._notes:
            say(note)
        seen, state = self._look()
        if self._as_this_run_would_have_it(seen, state) and state is not None and state.connected:
            say(SAYS_ALREADY_CONNECTED)
            return CONNECTED
        if self._by_hand_under_another_sign_in(seen, state):
            # Before the keychain, the browser and the entry: none of it
            # would make that daemon's connection this run's.
            say(SAYS_UNDER_ANOTHER_SIGN_IN)
            return NOT_CONNECTED
        signed_in_now = False
        # A computer that is connected with the sign-in this run would use
        # is signed in: its keychain is not asked, which may ask the
        # person in turn. One that is connected with another sign-in, or
        # does not say with which, is not known to be.
        if not self._signed_in_as_this_run_would(state):
            kept = self._kept_sign_in()
            if kept is None:
                return NOT_CONNECTED
            if not kept:
                if not self._sign_in():
                    return NOT_CONNECTED
                signed_in_now = True
        # Asked again: the keychain may have taken a minute and the
        # sign-in five, and a daemon with no sign-in ends meanwhile.
        # The moment is taken first: what a daemon found running at this
        # look writes after it is this run's to hear, a last word for a
        # sign-in AutoGPT refused among it.
        looked_at = self.computer.clock()
        seen, state = self._look()
        if not signed_in_now and self._as_this_run_would_have_it(seen, state):
            # It runs as this run would start it, and is on its way.
            began = looked_at
        else:
            started = self._start(seen, state)
            if started is None:
                return NOT_CONNECTED
            began = started
        say(SAYS_WAITING_TO_CONNECT)
        state = self._wait(began)
        if (
            not signed_in_now
            and state is not None
            and state.phase == local_state.STOPPED
            and state.why in local_state.NO_SIGN_IN
        ):
            # The sign-in it had is one AutoGPT took away, or no longer
            # takes: the one thing left that this run can do itself. What
            # is said of the computer if that fails is what the service
            # manager says of it now.
            self._look()
            say(SAYS_SIGNING_IN_AGAIN)
            if not self._sign_in():
                return NOT_CONNECTED
            started = self._start(*self._look())
            if started is None:
                return NOT_CONNECTED
            say(SAYS_WAITING_TO_CONNECT)
            began = started
            self._wait(began)
        return self._report(began)

    def _look(self) -> tuple[Service, local_state.State | None]:
        """What the service manager and the daemon say now. What a line
        says of the computer is said from the last of these looks, and
        from nothing an earlier one heard."""
        seen = self._service.look()
        state = self._state()
        if not seen.reachable or seen.at_login is None:
            self._at_login = None
        else:
            self._at_login = seen.at_login and self.entry.path.is_file()
        self._connected = state is not None and state.connected
        return seen, state

    def _as_this_run_would_have_it(self, seen: Service, state: local_state.State | None) -> bool:
        """Whether nothing is left for this run to write or to start: the
        one test for it.

        The service manager says the service is its own, read as its
        entry is now, enabled and running: the daemon's process is the
        one it runs. And the daemon says it was started as this run would
        start it, in the state it keeps for this AutoGPT: not for another
        or with another setting (a config file changed under it), not
        from an entry that has changed since, not by an earlier version.

        Each of these has to be a yes. Where the service manager could
        not be asked one of them, that is no yes.

        The entry's file has to hold what this run wants as well, since
        it is what the next login starts. It is never taken for more."""
        return (
            seen.reachable
            and seen.at_login is True
            and seen.loaded
            and seen.elsewhere is False
            and seen.pid is not None
            and state is not None
            and state.live
            and state.pid == seen.pid
            and state.started_as == self.entry.started_as
            and self.entry.as_wanted
        )

    def _signed_in_as_this_run_would(self, state: local_state.State | None) -> bool:
        """Whether the daemon says it is connected with the sign-in this
        run's entry uses. A daemon's state is kept for the address it
        connects to, and one address can be signed in to through more
        than one set of pages: "connected" there is not yet "with this
        sign-in". Nor is it where the daemon, of an earlier version, does
        not say which it uses. The keychain is then what knows whether
        this run's is kept."""
        return state is not None and state.connected and state.signs_in_as == self.entry.signs_in_as

    def _by_hand_under_another_sign_in(
        self, seen: Service, state: local_state.State | None
    ) -> bool:
        """Whether what connects the computer is not this run's
        connection: a daemon somebody started by hand, which says it uses
        another sign-in than the one this run's entry would. Its state is
        kept for the address it connects to, so it says "connected" where
        this run reads, and the computer is then connected under that
        sign-in and not the one this run was asked for.

        Asked wherever a daemon started by hand would be taken for this
        run's connection: before anything is done, before the entry is
        written or the service started beside it, and before each line
        that says "connected".

        A daemon that names no sign-in (a version from before it said
        one) is not known to use another, and is not said to: the
        keychain is asked whether this run's is kept (run)."""
        return (
            self._by_hand(seen, state)
            and state is not None
            and state.signs_in_as is not None
            and state.signs_in_as != self.entry.signs_in_as
        )

    def _on_by_hand_and_off_here(
        self, seen: Service, state: local_state.State | None
    ) -> tuple[str, ...]:
        """Of commands and computer use, the ones that what connects the
        computer has on and a daemon started from this run's entry runs
        without: a daemon somebody started by hand, with more on than
        this run asked for (`connect --disable-shell`), or than the entry
        in place and its config file leave on. A chat can still use each
        of them, so the computer is not connected as this run would have
        it, and no line says "connected" of it as if it were.

        Asked before each such line, and not before the entry is written:
        the entry is what holds a switch off from the next login on, and
        the service's own start beside a daemon started by hand ends by
        itself.

        Only what the daemon has on and the entry has off. One started by
        hand with less on than the entry is connected, and nothing that
        was turned off runs. A daemon of a version from before it said
        whether commands are on is taken to have them on, as everywhere
        (local_state.State.commands)."""
        if state is None or not self._by_hand(seen, state):
            return ()
        on = {"enable_shell": state.commands, "enable_computer_use": state.computer_use}
        return tuple(setting for setting in self.entry.without if on[setting])

    @staticmethod
    def _by_hand(seen: Service, state: local_state.State | None) -> bool:
        """Whether what connects the computer was started by hand: a
        daemon says it is connected, and the service manager says that
        daemon's process is not the one it runs. Said of nothing the
        service manager runs, and of nothing where it could not be asked:
        a session that can't reach it (one from `su`, say) can be on a
        computer whose service runs and is connected."""
        return seen.reachable and state is not None and state.connected and state.pid != seen.pid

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
        """Say that the keychain kept this run from going on, what is
        known of the computer, and what to do. `problem` is the keychain's
        failure, or None where it gave no answer in time. Never the
        failure's own text: one from a write can hold what was being
        written.

        A keychain that can't be read says nothing of whether a sign-in
        is kept in it: only a write that failed, of a sign-in just made,
        leaves the computer known to be without one."""
        say = self.computer.say
        linux = self.computer.platform != "darwin"
        keeps = "it is where AutoGPT keeps its sign-in"
        wrote = did != "read"
        # What is said of the computer below is asked now: the keychain
        # may have taken a minute to say this, and the sign-in before a
        # write that failed five.
        self._look()
        then = says_how_to_unlock(
            self.computer.platform,
            connects_by_itself=self._at_login is True and not wrote and not self._connected,
        )
        if problem is None:
            say(
                f"This computer's keychain did not answer within {KEYCHAIN_SECONDS:g} seconds, "
                f"and {keeps}. It may be waiting, on this computer's screen, for your password. "
                "If nothing there asks for one, the keychain may have only just been made, at "
                "this account's first login at the desktop: log out there and in again."
            )
        elif isinstance(problem, keyring.errors.NoKeyringError | keyring.errors.InitError):
            # From this terminal: a session that is no login of the
            # person's own reaches no keychain on a computer that has one.
            said = (
                "No keychain can be reached from this terminal, and one is where AutoGPT keeps "
                "its sign-in."
            )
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
        say(self._says_how_it_is_left(signed_in=False if wrote else None))
        say(then)
        say(f"  {self._typed('connect')}")

    def _says_how_it_is_left(self, *, signed_in: bool | None) -> str:
        """What is known of a computer this run leaves without having
        started anything. `signed_in` is False where no sign-in is kept
        (the keychain said so, and none was made), and None where the
        keychain could not be read. Whether it starts at login is the
        service manager's last word: yes, no, or not to be had."""
        here = f"AutoGPT is installed on {self._here()}"
        if signed_in is None:
            if self._connected:
                return (
                    f"{SAYS_CONNECTED_NOW}. Whether the sign-in this run would use is kept "
                    "can't be read until the keychain can be, so nothing was changed."
                )
            if self._at_login is None:
                return f"{here}. {SAYS_SIGN_IN_NOT_READ}, and {SAYS_START_AT_LOGIN_NOT_CHECKED}."
            if self._at_login:
                return f"{here} and set to start at login. {SAYS_SIGN_IN_NOT_READ}."
            return f"{here}, and not set to start at login. {SAYS_SIGN_IN_NOT_READ}."
        if self._at_login is None:
            return (
                f"{here}, but it is not signed in. Whether it is set to start at login could "
                "not be checked from this terminal."
            )
        return SAYS_NOT_SIGNED_IN_BUT_AT_LOGIN if self._at_login else SAYS_NOT_SIGNED_IN

    def _sign_in(self) -> bool:
        """Sign this computer in, in a browser. Says how it went, and
        returns whether a sign-in is kept now."""
        from .auth import CallbackPortsBusy, OAuthDenied, SignInBusyError, SignInTimedOut

        say = self.computer.say
        try:
            self._sign_in_in_a_browser(self._ask)
        except OAuthDenied as exc:
            if str(exc) == _CANCELLED_BY_THE_PERSON:
                # The person pressed Cancel there: nobody refused them.
                say(SAYS_SIGN_IN_CANCELLED)
            else:
                # AutoGPT's own reason, kept to printable text (auth).
                say(f"AutoGPT refused the sign-in: {exc}")
        except SignInTimedOut:
            say(SAYS_NOBODY_SIGNED_IN)
        except CallbackPortsBusy as busy:
            say(says_no_port_is_free(busy.first, busy.last))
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
        # Asked now, and not as it was when the browser opened, up to
        # five minutes ago.
        self._look()
        say(self._says_how_it_is_left(signed_in=False))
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
            say(says_where_the_sign_in_ends(port))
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

    def _start(self, seen: Service, state: local_state.State | None) -> float | None:
        """Write the entry where its file is not as wanted, and have the
        service manager read it, turn it on and start it: all of it, each
        time. Returns when the start was asked for, or None once it has
        said why it could not be."""
        if self._by_hand_under_another_sign_in(seen, state):
            # It was started while the keychain or the person was waited
            # for: nothing is written or started beside it.
            self.computer.say(SAYS_UNDER_ANOTHER_SIGN_IN)
            return None
        if not seen.reachable:
            # Before the entry is written: with nothing to hand it to, it
            # would be a file that starts nothing.
            self._not_started(
                f"AutoGPT is installed and signed in on {self._here()}, but this run could not "
                "set it to start at login or start it",
                self._no_service_manager(seen),
            )
            return None
        could_not_start = (
            "AutoGPT is installed and signed in on this computer, but could not be set to "
            "start at login and started"
        )
        if not self.entry.as_wanted:
            # Before the write, which takes an earlier version's agent
            # away (macOS): what the start below would stop at, with that
            # agent already gone and this one not loaded.
            not_answered = self._service.not_answered(seen)
            if not_answered is not None:
                self._not_started(could_not_start, not_answered)
                return None
            left_running = self._service.would_stop_what_runs()
            if left_running is not None:
                self.computer.say(left_running)
                self.computer.say(f"  {self._typed('connect')}")
                return None
            # What the file holds before this run writes it, to put back
            # where the write turns out to leave two that start at login.
            try:
                before, can_put_back = self.entry.held(), True
            except OSError:
                before, can_put_back = None, False
            try:
                written = self.entry.write()
            except (install.AutostartError, OSError, ValueError) as exc:
                reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
                self._not_started(
                    "AutoGPT is installed and signed in on this computer, but could not be set "
                    "to start at login",
                    f"{self.entry.path} could not be written ({reason}).",
                )
                return None
            # What `install` could not take away of an earlier version's
            # entry, which it says in its notes: not loaded beside it.
            left = says_what_is_left_of_an_earlier_version(
                written.former_stuck, written.former_entry_problem
            )
            if left is not None:
                if written.former_entry_problem is not None:
                    # The earlier version's entry is still in its place,
                    # and this one, left beside it, would be loaded with
                    # it at the next login. `install` writes this one
                    # first, so that a write that fails leaves the earlier
                    # one to start: what it wrote is taken back here.
                    if not (can_put_back and self.entry.put_back(before)):
                        left += (
                            f". {self.entry.path} could not be put back as it was either, so "
                            "both would start at the next login: remove one of the two"
                        )
                self._not_started(could_not_start, left)
                return None
        began = self.computer.clock()
        problem = self._service.start(seen)
        if problem == NO_LOGIN_AT_THE_SCREEN:
            self._nobody_at_the_screen()
            return None
        if problem is not None:
            self._not_started(could_not_start, problem)
            return None
        return began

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

    def _connected_and_not_checked(self, seen: Service) -> None:
        """Say that the computer is connected, and that whether it
        connects by itself at each login could not be checked, with why:
        the service manager, whose word that is, could not be asked. Who
        started what is connected is its word too, and is not said."""
        say = self.computer.say
        why = seen.not_at_login if seen.reachable else self._no_service_manager(seen)
        say(f"{SAYS_CONNECTED_NOW}. {SAYS_AT_LOGIN_NOT_CHECKED}: {why}")
        if seen.reachable or self.computer.platform == "darwin":
            say("To check it, run this again:")
        else:
            say(
                "To check it and set it, run this again from a terminal of your own login, at "
                "this computer's desktop or over SSH:"
            )
        say(f"  {self._typed('connect')}")

    def _nobody_at_the_screen(self) -> None:
        """Say how a Mac is left that nobody is logged in at: the entry is
        written, and nothing that runs was touched. That launchd loads
        the entry at the next login there is said only where launchd
        says it does not keep the job off, which it may not be able to
        say with nobody logged in."""
        say = self.computer.say
        seen, state = self._look()
        if self._by_hand_under_another_sign_in(seen, state):
            say(SAYS_UNDER_ANOTHER_SIGN_IN)
            return
        more_on = self._on_by_hand_and_off_here(seen, state)
        if more_on:
            say(says_by_hand_with_more_on(more_on))
            return
        if seen.at_login is True:
            next_login = SAYS_AT_THE_NEXT_LOGIN_THERE
        elif seen.at_login is None:
            next_login = (
                "Its start-at-login entry is written. Whether launchd starts it the next time "
                f"you log in at this Mac's screen could not be checked: {seen.not_at_login} "
                "Run this again after that login to be sure."
            )
        else:
            next_login = (
                "Its start-at-login entry is written, but it does not start at the next login "
                f"as things stand: {seen.not_at_login} Run this again after you log in at this "
                "Mac's screen."
            )
        if state is not None and state.connected:
            connected = (
                SAYS_CONNECTED_BY_HAND + "." if self._by_hand(seen, state) else SAYS_LEFT_RUNNING
            )
            say(f"{connected} {next_login}")
            return
        say(f"{SAYS_NOT_RUNNING_ON_THIS_MAC} {next_login}")
        say(SAYS_START_IT_YOURSELF)
        say(f"  {self._typed('start')}")

    def _not_started(self, left: str, reason: str) -> None:
        """Say how the computer is left where AutoGPT could not be set to
        start at login and started, and why. How it is left is asked now,
        after what was tried: a step that failed may have stopped what
        ran, or left it running, and may have come after the step that
        turned the service on. A computer that is connected is said to
        be, by hand only where the service manager says the daemon is not
        its own, and is not told to start what runs. `left` is how one
        that is not connected is left, where the service manager does not
        say that it starts at login."""
        say = self.computer.say
        seen, state = self._look()
        if self._by_hand_under_another_sign_in(seen, state):
            say(SAYS_UNDER_ANOTHER_SIGN_IN)
            return
        more_on = self._on_by_hand_and_off_here(seen, state)
        if more_on:
            say(says_by_hand_with_more_on(more_on))
            return
        if state is not None and state.connected:
            if self._at_login is None:
                self._connected_and_not_checked(seen)
                return
            connected = SAYS_CONNECTED_BY_HAND if self._by_hand(seen, state) else SAYS_CONNECTED_NOW
            if self._at_login:
                say(
                    f"{connected}, and is set to connect by itself each time you log in, but "
                    f"this run did not finish: {reason}"
                )
            else:
                say(f"{connected}, but it could not be set to start at login: {reason}")
            return
        if self._at_login:
            left = (
                f"AutoGPT is installed and signed in on {self._here()} and set to start at "
                "login, but it could not be started now"
            )
        say(f"{left}: {reason}")
        say(SAYS_START_IT_YOURSELF)
        say(f"  {self._typed('start')}")

    def _wait(self, began: float) -> local_state.State | None:
        """Wait for the daemon to say it is connected, or that it stopped
        for something no wait clears. Returns its word, or None where it
        said nothing since `began`: what its file held before is an
        earlier run's last word, and not of this start."""
        computer = self.computer
        deadline = computer.monotonic() + CONNECT_SECONDS
        while True:
            state = self._of_this_start(self._state(), began)
            if state is not None:
                if state.connected or (state.live and state.phase == local_state.PAUSED):
                    return state
                if state.phase == local_state.STOPPED and state.why in _NO_WAIT_HELPS:
                    return state
            if computer.monotonic() >= deadline:
                return state
            computer.sleep(POLL_SECONDS)

    @staticmethod
    def _of_this_start(state: local_state.State | None, began: float) -> local_state.State | None:
        """What the daemon says, where that is of the start counted from
        `began`: its daemon is alive, or it was written since. None for
        anything else its file holds, which is an earlier run's last word."""
        if state is not None and not (state.live or state.written_at >= began):
            return None
        return state

    def _report(self, began: float) -> int:
        """The last lines. The service manager and the daemon are asked
        once more, and what is said is what they say at this look, in
        both directions: a daemon that said "connected" to the wait and
        has ended since is not connected, and one that connected just
        after the wait gave up is. What the daemon says is this start's
        by the test the wait goes by (_of_this_start), so that an earlier
        run's last word is no more this look's than it was the wait's.
        "Starts each time you log in" is the service manager's word at
        this look."""
        say = self.computer.say
        seen, state = self._look()
        state = self._of_this_start(state, began)
        if state is not None and state.connected:
            return self._report_connected(seen, state)
        if self._at_login:
            set_up = SAYS_SET_UP
        elif self._at_login is None:
            set_up = f"{SAYS_SIGNED_IN_ONLY} (whether it starts at each login could not be checked)"
        else:
            set_up = f"{SAYS_SIGNED_IN_ONLY} (it is not set to start at each login)"
        if state is not None and state.live and state.phase == local_state.PAUSED:
            say(
                "AutoGPT is set to start at login on this computer, but it is paused, so it "
                "is not connected. To connect it:"
                if self._at_login
                else "AutoGPT is paused on this computer, so it is not connected. To connect it:"
            )
            say(f"  {self._typed('resume')}")
            return NOT_CONNECTED
        if state is None or (not state.live and state.phase != local_state.STOPPED):
            if seen.reachable and seen.pid is not None:
                # Nothing was heard of this start, and the service manager
                # says it runs: that is what is true of it.
                say(f"{set_up}, and {SAYS_RUNS_AND_HAS_NOT_SAID}. To see how it is doing:")
                say(f"  {self._typed('status')}")
                return NOT_CONNECTED
            # Nothing was heard of this start, or its daemon is gone
            # without a last word.
            say(f"{set_up}, but it is not running. Its log says why:")
            say(f"  {self._log}")
            return NOT_CONNECTED
        if state.phase == local_state.STOPPED:
            if state.why in local_state.NO_SIGN_IN:
                say(
                    f"{set_up}, but AutoGPT did not accept its sign-in, so it is not "
                    "connected. Its log says why:"
                )
            else:
                why = local_state.WHY.get(state.why or "", local_state.WHY["ended"])
                say(f'{set_up}, but it is not connected. It says: "{why}" Its log:')
            say(f"  {self._log}")
            return NOT_CONNECTED
        # A keychain that is waited for is waiting for a person: nothing
        # is tried again meanwhile.
        keeps_trying = "" if state.why == local_state.KEYCHAIN else " It keeps trying."
        say(
            f'{set_up}, but it has not connected yet. It says: "'
            f'{local_state.describe(state)}"{keeps_trying} To see how it is doing:'
        )
        say(f"  {self._typed('status')}")
        return NOT_CONNECTED

    def _report_connected(self, seen: Service, state: local_state.State) -> int:
        """The last line, of a computer whose daemon says it is connected
        at the look made for it. Each half is said only of what was heard
        then: that the service manager starts the service at each login,
        and whether the daemon is its own. Where it could not be asked,
        neither is said."""
        say = self.computer.say
        if self._by_hand_under_another_sign_in(seen, state):
            # Connected, and not as this run was asked to connect it.
            say(SAYS_UNDER_ANOTHER_SIGN_IN)
            return NOT_CONNECTED
        more_on = self._on_by_hand_and_off_here(seen, state)
        if more_on:
            # Connected, with what this run's entry runs without.
            say(says_by_hand_with_more_on(more_on))
            return NOT_CONNECTED
        if self._at_login is None:
            self._connected_and_not_checked(seen)
            return NOT_CONNECTED
        if not (seen.at_login and self.entry.as_wanted):
            why = seen.not_at_login or f"{self.entry.path} is not as this run wrote it."
            say(
                f"{SAYS_CONNECTED_NOW}, but it is not set to connect by itself each time you "
                f"log in: {why}"
            )
            return NOT_CONNECTED
        if self._by_hand(seen, state):
            say(SAYS_BY_HAND_AND_AT_LOGIN)
            return CONNECTED
        say(SAYS_CONNECTED)
        ends_at_logout = self._ends_at_logout()
        if ends_at_logout is not False:
            say(SAYS_KEEPS_RUNNING_WHILE_LOGGED_IN if ends_at_logout else SAYS_LOGOUT_NOT_CHECKED)
            say(SAYS_AFTER_A_RESTART)
        return CONNECTED

    def _ends_at_logout(self) -> bool | None:
        """Whether the service ends when this session does: on Linux, one
        that came in over SSH, for an account systemd doesn't keep a
        manager running for (lingering). None where the login manager
        did not say whether the account lingers: not known, and said so."""
        computer = self.computer
        if computer.platform == "darwin" or not computer.environ.get("SSH_CONNECTION"):
            return False
        asked = computer.run(
            ["loginctl", "show-user", str(computer.uid), "--property=Linger"], ASK_SECONDS
        )
        lingers = {"Linger=yes": False, "Linger=no": True}
        return lingers.get(asked.output.strip()) if asked.succeeded else None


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
