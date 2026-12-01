"""The tray program's icon, tooltip and menu for a state, as data.

No OS code: each OS's tray (windows.py, and later the macOS menu bar and
a Linux tray) draws what `view` returns and reports the entry a person
chose by its Action. So what the menu holds in each state is decided, and
tested, in one place.

Every word here is read by a person: this computer, AutoGPT, connected,
signed in. None names a part of the program.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum

from .. import local_state
from ..local_state import STOPPED, State

NAME = "AutoGPT"


class Icon(StrEnum):
    """Which picture the tray shows. IN_USE is the one to notice."""

    CONNECTED = "connected"
    DISCONNECTED = "disconnected"
    PAUSED = "paused"
    IN_USE = "in-use"


class Action(StrEnum):
    """What choosing an entry does (app.Tray.choose)."""

    SIGN_IN = "sign-in"
    SIGN_OUT = "sign-out"
    PAUSE = "pause"
    RESUME = "resume"
    CONNECT = "connect"
    COMPUTER_USE = "computer-use"
    OPEN_LOGS = "open-logs"
    START_AT_LOGIN = "start-at-login"
    QUIT = "quit"


class Doing(StrEnum):
    """Something the person asked for that is still under way, in the words
    the menu's first line shows meanwhile."""

    STARTING = "Starting."
    SIGNING_IN = "Finish signing in in your browser."
    SIGNING_OUT = "Signing out."
    WORKING = "One moment."


@dataclass(frozen=True)
class Entry:
    """One line of the menu. With no action it is text, and with no label
    a separator. `checked` is None for an entry that takes no tick."""

    label: str = ""
    action: Action | None = None
    enabled: bool = True
    checked: bool | None = None


@dataclass(frozen=True)
class Facts:
    """What the menu is made from."""

    # What the daemon says of itself (local_state.read), if anything.
    state: State | None
    now: float
    # Whether the program is keeping a daemon running, or starting it again.
    keeping: bool
    # Whether the pause file is there, which the daemon may not have seen yet.
    paused: bool
    # Whether this computer is signed in; None while that isn't known.
    signed_in: bool | None
    # The program's own setting, which it starts the daemon with.
    computer_use: bool
    # None where this OS's tray can't set it.
    start_at_login: bool | None
    doing: Doing | None = None
    # Computer use is on in this computer's own settings (a config file,
    # the environment), which a daemon reads whatever it is started with.
    computer_use_required: bool = False


@dataclass(frozen=True)
class View:
    icon: Icon
    tooltip: str
    menu: tuple[Entry, ...]


def view(facts: Facts) -> View:
    """What the tray shows for `facts`."""
    icon, said = _headline(facts)
    free = facts.doing is None
    menu = (
        Entry(said, enabled=False),
        # Room for "An update is ready", when the program updates itself.
        Entry(),
        _sign_in_or_out(facts, free),
        _pause_or_resume(facts, free),
        _computer_use(facts, free),
        Entry("Open logs", Action.OPEN_LOGS),
        Entry(
            "Start at login",
            Action.START_AT_LOGIN,
            enabled=free and facts.start_at_login is not None,
            checked=bool(facts.start_at_login),
        ),
        Entry(),
        Entry("Quit", Action.QUIT),
    )
    return View(icon, f"{NAME}\n{said}", menu)


def _headline(facts: Facts) -> tuple[Icon, str]:
    """The icon, and the state in a sentence: the menu's first line and the
    tooltip's second."""
    state = facts.state
    if facts.doing is Doing.WORKING:
        # A moment's work (a setting being changed, a pause being set) says
        # nothing of the connection: the icon stays what the connection
        # makes it, under the words for the work.
        icon, _ = _headline(replace(facts, doing=None))
        return icon, facts.doing.value
    if facts.doing is not None and facts.doing is not Doing.STARTING:
        return Icon.DISCONNECTED, facts.doing.value
    if facts.signed_in is False:
        # No sign-in kept, or one AutoGPT didn't take, or one it took away.
        # The last two are said as that: signing in again isn't a surprise
        # then when it ends the same, and Sign in is what the menu offers.
        why = state.why if state is not None and state.phase == STOPPED else None
        told = why if why in ("refused", "revoked") else "signed_out"
        return Icon.DISCONNECTED, local_state.WHY[told]
    if facts.paused:
        return Icon.PAUSED, "Paused."
    if state is not None and state.live:
        # A daemon says where it stands: the program's own, or one that
        # something else started and that has the connection.
        icon = Icon.DISCONNECTED
        if state.connected:
            icon = Icon.IN_USE if state.in_use(facts.now) else Icon.CONNECTED
        return icon, local_state.describe(state, facts.now)
    if facts.keeping or facts.doing is Doing.STARTING:
        # Between two runs of a daemon that is being started again, its
        # last word says why; before its first word, nothing does.
        if state is not None and state.phase == STOPPED:
            return Icon.DISCONNECTED, local_state.describe(state, facts.now)
        return Icon.DISCONNECTED, Doing.STARTING.value
    if state is not None and state.phase == STOPPED and state.why != "stopped":
        return Icon.DISCONNECTED, local_state.describe(state, facts.now)
    return Icon.DISCONNECTED, "Not connected."


def _sign_in_or_out(facts: Facts, free: bool) -> Entry:
    if facts.signed_in:
        return Entry("Sign out", Action.SIGN_OUT, enabled=free)
    # Not offered before the daemon has said whether it is signed in.
    return Entry("Sign in…", Action.SIGN_IN, enabled=free and facts.signed_in is False)


def _computer_use(facts: Facts, free: bool) -> Entry:
    """The switch shows what a daemon runs with, and can be chosen only
    where choosing it changes that."""
    state = facts.state
    running = state is not None and state.live
    if state is not None and running and not facts.keeping:
        # A daemon something else started (at a terminal, say) has the
        # connection, with the setting it was started with: the program's
        # own setting is for the daemon it starts, and changes nothing here.
        return Entry("Computer use", Action.COMPUTER_USE, enabled=False, checked=state.computer_use)
    # On in the computer's own settings, which the menu can't turn off:
    # as the program read them, or as a daemon shows that runs with it
    # while the program's setting is off.
    seen = state is not None and running and state.computer_use and not facts.computer_use
    forced = facts.computer_use_required or seen
    return Entry(
        "Computer use",
        Action.COMPUTER_USE,
        enabled=free and not forced,
        checked=facts.computer_use or forced,
    )


def _pause_or_resume(facts: Facts, free: bool) -> Entry:
    if facts.paused:
        return Entry("Resume", Action.RESUME, enabled=free)
    # A daemon the program doesn't keep can still run: one started in a
    # terminal has the connection, and a pause is its to take as well.
    running = facts.keeping or (facts.state is not None and facts.state.live)
    if not running and facts.signed_in is not False:
        # The daemon stopped for a reason of its own (another copy took the
        # connection, a setting): the person says when to try again.
        return Entry("Connect", Action.CONNECT, enabled=free)
    return Entry("Pause", Action.PAUSE, enabled=free and bool(facts.signed_in))


__all__ = ["NAME", "Action", "Doing", "Entry", "Facts", "Icon", "View", "view"]
