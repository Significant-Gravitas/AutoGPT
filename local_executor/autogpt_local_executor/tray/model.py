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
from ..local_state import CONNECTED, STOPPED, State

NAME = "AutoGPT"
# What Windows lists the app as, where it stands among other programs and
# not in a window of its own: in the Start menu, in the list of installed
# apps and among what starts at login (windows.RUN_NAME, and TITLE in
# scripts/pack_windows_setup.py, which a test holds to this). Not NAME
# alone there. AutoGPT's desktop app is another program of this project,
# installed on some of the same computers, and takes that name for its own
# shortcut and its own entries: Setup would write over its shortcut, and
# the list of installed apps would show two things with one name.
LISTED_AS = "AutoGPT Local PC"
# How long after the last request this computer still counts as in use, for
# an update: a chat's work is many requests with the model's thinking
# between them, and an update that went in between two of them would take
# the computer away in the middle of that work. The daemon counts it, from
# the end of the last request, when it is asked to stop if nothing is using
# the computer (local_state.ask_to_stop_if_idle). What it wrote of a chat's
# last request is held to the same time here, to tell when to ask (idle).
HELD_SECONDS = 5 * 60.0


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
    UPDATE = "update"
    QUIT = "quit"


class Doing(StrEnum):
    """Something the person asked for that is still under way, in the words
    the menu's first line shows meanwhile."""

    STARTING = "Starting."
    SIGNING_IN = "Finish signing in in your browser."
    SIGNING_OUT = "Signing out."
    UPDATING = "Installing an update. AutoGPT starts again in a moment."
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
    # A newer version that is fetched and waits to be put in place, where
    # the app keeps itself up to date (updates.py): its number.
    update: str | None = None
    # A dialog of the program's is up, or the first start's is about to be:
    # a person is at this computer, reading it or about to.
    dialog_up: bool = False


@dataclass(frozen=True)
class View:
    icon: Icon
    tooltip: str
    menu: tuple[Entry, ...]


def view(facts: Facts) -> View:
    """What the tray shows for `facts`."""
    icon, said = _headline(facts)
    free = facts.doing is None
    # Chosen, it is put in place now. Left alone, it goes in by itself once
    # nothing is using this computer.
    update = (Entry(UPDATE_READY, Action.UPDATE, enabled=free),) if facts.update else ()
    menu = (
        Entry(said, enabled=False),
        *update,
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


def other_connection(facts: Facts) -> bool:
    """Whether a daemon has this computer's connection that the program
    didn't start: one from a terminal, say."""
    return facts.state is not None and facts.state.live and not facts.keeping


def by_itself(facts: Facts) -> bool:
    """Whether the app may now try, unasked, to put a version that waits in
    place.

    Never while a daemon it didn't start has the connection: the updater
    ends every program that runs from the app's folder, which that daemon
    may be, and it is not the app's to stop unasked. And only while what
    the daemon wrote says that nothing is using this computer (idle). That
    is a moment old, so it only says when to ask: the daemon is then asked
    to stop if nothing is using the computer, and says for itself whether
    that is so (app.Tray._update_if_idle).

    Not while the program's own daemon is kept and has no word that
    stands: one that is still starting, or between two runs, is not there
    to be asked yet.

    And not while a dialog of the program's is up, whichever it is. A
    person is at it, and the program would end under their hands, with
    the dialog: the first start's, with its Sign in, would not come again,
    since a first start is one only once. With no sign-in yet no daemon
    runs, so nothing else would hold the version back. (An update a person
    chooses in the menu is theirs to choose, dialog or not.)"""
    state = facts.state
    if facts.dialog_up:
        return False
    if facts.keeping and not (state is not None and state.live):
        return False
    return not other_connection(facts) and idle(facts)


def idle(facts: Facts) -> bool:
    """Whether nothing is using this computer, as far as the daemon that
    has the connection has written: no request of a chat is under way, no
    chat had one within HELD_SECONDS, and nothing a person chose in the
    menu is still going on. What decides whether a question is asked
    before an update a person chose, and when the app asks its daemon for
    one of its own (by_itself).

    It goes by what the daemon that has the connection says, whichever
    program started it. With none running (signed out, stopped) and with
    one that isn't connected (paused, still connecting) no chat reaches
    this computer."""
    if facts.doing is not None:
        return False
    state = facts.state
    if state is None or not state.live:
        return True
    if state.busy:
        return False
    if state.phase != CONNECTED or state.last_work_at is None:
        return True
    return not 0 <= facts.now - state.last_work_at < HELD_SECONDS


@dataclass(frozen=True)
class Asked:
    """A question for a small dialog: its title, a heading, the text under
    it and the buttons, the first of which is the one to press."""

    title: str
    heading: str
    text: str
    buttons: tuple[str, ...]


# What the first start after Setup shows. A person has just opened Setup,
# and nothing else on the screen says that anything happened: Windows keeps
# a new icon out of sight.
WELCOME_HEADING = f"{NAME} is on this computer"
WELCOME_ICON = (
    "Its icon is in the notification area, by the clock. Windows may keep a new icon out "
    "of sight: choose the arrow there to see it."
)
# Where to find it again once it has been quit: under the name Windows
# lists it by, which is not the name on this dialog. Said with where the
# icon is, as one paragraph.
WELCOME_START_MENU = f"In the Start menu it is {LISTED_AS}."
WELCOME_AT_LOGIN = (
    f"{NAME} now starts when you sign in to Windows. To turn that off, choose its icon, "
    "then Start at login."
)
# Where the first start could not turn that on: said in the same place,
# with where to try again. The menu's entry says why when it is chosen.
WELCOME_NOT_AT_LOGIN = (
    f"{NAME} could not be set to start when you sign in to Windows. To try again, choose "
    "its icon, then Start at login."
)
WELCOME_SIGN_IN = f"Sign in to connect this computer to your {NAME} account."
WELCOME_SIGNED_IN = f"This computer is signed in to {NAME}."
SIGN_IN_NOW, NOT_NOW, OK = "Sign in", "Not now", "OK"

UPDATE_READY = "An update is ready: install now"
UPDATE_TITLE = "Install the update now?"
UPDATE_TEXT = (
    "A chat is using this computer. Installing the update disconnects the computer for "
    "a moment, and what the chat is doing may fail.\n\nInstall it now?"
)
# Where nothing was using the computer when the update was chosen, by what
# the connection had last said of itself, and it did not then say so for
# itself when asked: the app does not know that a chat is using it.
UPDATE_UNSURE_TEXT = (
    "A chat may be using this computer. Installing the update disconnects the computer "
    "for a moment, and what a chat is doing may fail.\n\nInstall it now?"
)
# With a connection the program didn't start: said whether or not a chat is
# using it, since stopping it is not something the menu otherwise does.
UPDATE_OTHER_TEXT = (
    "This computer's connection to AutoGPT is running, and was started outside this app. "
    "Installing the update stops that connection, and what a chat is doing on this "
    "computer may fail. AutoGPT then starts the connection itself.\n\nInstall it now?"
)


def welcome(*, signed_in: bool, starts_at_login: bool, could_not: bool = False) -> Asked:
    """The first start's dialog: that the app is here, where its icon is
    and what it is called in the Start menu, that it now starts at login
    (when that was turned on) and where to turn it off, and the sign-in,
    which the first button starts.

    `could_not` where the first start tried to turn start at login on and
    couldn't: the dialog says so in the same place, and where to try
    again. Left out, the dialog said nothing of starting at login, and a
    person took the app for one that does, as an app Setup installed is
    expected to. In this one dialog, and in no second one."""
    said = [f"{WELCOME_ICON} {WELCOME_START_MENU}"]
    if starts_at_login:
        said.append(WELCOME_AT_LOGIN)
    elif could_not:
        said.append(WELCOME_NOT_AT_LOGIN)
    said.append(WELCOME_SIGNED_IN if signed_in else WELCOME_SIGN_IN)
    buttons = (OK,) if signed_in else (SIGN_IN_NOW, NOT_NOW)
    return Asked(NAME, WELCOME_HEADING, "\n\n".join(said), buttons)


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
    # Stopped because it was asked to, at once or if nothing was using this
    # computer, needs no reason given.
    asked_to = ("stopped", local_state.IDLE)
    if state is not None and state.phase == STOPPED and state.why not in asked_to:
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


__all__ = [
    "HELD_SECONDS",
    "LISTED_AS",
    "NAME",
    "Action",
    "Asked",
    "Doing",
    "Entry",
    "Facts",
    "Icon",
    "View",
    "by_itself",
    "idle",
    "other_connection",
    "view",
    "welcome",
]
