"""The tray program's icon, tooltip and menu for a state, as data.

No OS code: each OS's tray (windows.py, macos.py, and later a Linux tray)
draws what `view` returns and reports the entry a person chose by its
Action. So what the menu holds in each state is decided, and tested, in
one place.

An OS has its own manner (Manner): where its menu keeps what, what its
first window is made of, and its own words for where the icon is. The
states, the entries and what choosing one does are the same in each.

Every word here is read by a person: this computer, this Mac, AutoGPT,
connected, signed in. None names a part of the program.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum

from .. import local_state, what_is_on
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
# The menu's two switches for what a connected computer lets AutoGPT do
# besides work with files: see the screen and control the mouse and
# keyboard, and run commands. Both are on unless a person turned one off.
COMPUTER_USE = "Computer use"
COMMANDS = "Commands"


class Manner(StrEnum):
    """Whose manner the program speaks in and arranges its menu in: an OS's
    tray says its own (app.Shell), and one that says none is Windows'."""

    WINDOWS = "windows"
    MAC = "mac"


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
    COMMANDS = "commands"
    OPEN_LOGS = "open-logs"
    # A Mac's window for what macOS has to allow (walk.py).
    STEP = "step"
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
    # The program's own setting, which it starts the daemon with: on
    # unless a person turned it off in the menu.
    computer_use: bool
    # None where this OS's tray can't set it.
    start_at_login: bool | None
    doing: Doing | None = None
    # What this computer's own settings (a config file, the environment)
    # say of computer use, on or off, which the menu then can't change:
    # it is changed where it was set. None where they say nothing.
    computer_use_fixed: bool | None = None
    # The same two for commands.
    commands: bool = True
    commands_fixed: bool | None = None
    # A newer version that is fetched and waits to be put in place, where
    # the app keeps itself up to date (updates.py): its number.
    update: str | None = None
    # A dialog of the program's is up, or the first start's is about to be:
    # a person is at this computer, reading it or about to.
    dialog_up: bool = False
    # On a Mac whose connection is the app's own and has computer use:
    # whether macOS still has something to allow, by the app's own look
    # (walk.py). None where that is not known, or there is no such look.
    step_left: bool | None = None
    # Whether something macOS allowed before was found taken back.
    step_lost: bool = False


@dataclass(frozen=True)
class View:
    icon: Icon
    tooltip: str
    menu: tuple[Entry, ...]
    # A mark on the icon for something a person should look at: macOS
    # took back what it had allowed.
    attention: bool = False


def view(facts: Facts, manner: Manner = Manner.WINDOWS) -> View:
    """What the tray shows for `facts`, with the menu as `manner` keeps
    one: the same entries in each, in that OS's order."""
    icon, said = _headline(facts)
    free = facts.doing is None
    # Chosen, it is put in place now. Left alone, it goes in by itself once
    # nothing is using this computer.
    update = (Entry(UPDATE_READY, Action.UPDATE, enabled=free),) if facts.update else ()
    first = (Entry(said, enabled=False), *_not_working(facts), *update, Entry())
    sign_in_or_out = _sign_in_or_out(facts, free)
    pause_or_resume = _pause_or_resume(facts, free)
    switches = (_computer_use(facts, free), _commands(facts, free))
    logs = Entry("Open logs", Action.OPEN_LOGS)
    at_login = Entry(
        "Start at login",
        Action.START_AT_LOGIN,
        enabled=free and facts.start_at_login is not None,
        checked=bool(facts.start_at_login),
    )
    menu: tuple[Entry, ...]
    if manner is Manner.MAC:
        # What takes a tick together, then what is done once, and the
        # app's name on the entry that quits it, as a Mac's menus have it.
        menu = (
            *first,
            *switches,
            at_login,
            Entry(),
            pause_or_resume,
            sign_in_or_out,
            logs,
            Entry(),
            Entry(f"Quit {NAME}", Action.QUIT),
        )
    else:
        menu = (
            *first,
            sign_in_or_out,
            pause_or_resume,
            *switches,
            logs,
            at_login,
            Entry(),
            Entry("Quit", Action.QUIT),
        )
    tooltip = f"{NAME}\n{said}"
    if facts.step_lost:
        # The mark alone says nothing to someone who can't see it.
        tooltip = f"{tooltip}\n{MAC_LOST}"
    return View(icon, tooltip, menu, attention=facts.step_lost)


def said(facts: Facts) -> str:
    """Where the connection stands, in the sentence the menu's first line
    has for it."""
    return _headline(facts)[1]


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
class Window:
    """What a question's text is made of, for an OS's tray that draws a
    window of its own for it (macOS), in the order it is read: a sentence
    under the heading, a list with the line that leads into it, and notes
    under the list in smaller letters."""

    lead: str
    intro: str
    does: tuple[str, ...]
    notes: tuple[str, ...]


@dataclass(frozen=True)
class Asked:
    """A question for a small dialog: its title, a heading, the text under
    it and the buttons, the first of which is the one to press. `window`
    is the same text in its parts, where the question has them."""

    title: str
    heading: str
    text: str
    buttons: tuple[str, ...]
    window: Window | None = None
    # The buttons after which a window of the app's own stays up, for what
    # follows in its place (a Mac's first window goes on to what macOS
    # has to allow: walk.py). The question is answered all the same.
    goes_on: frozenset[str] = frozenset()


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

# The same on a Mac, where the app shows a window of its own at its first
# start, the icon is in the menu bar, and the computer is this Mac. What a
# connected Mac lets AutoGPT do is said as a list, in the lines the page
# that approves the sign-in has (ConnectThisComputer.tsx, which a test
# holds these to): a person reads the one and then the other.
MAC_WELCOME_HEADING = f"{NAME} is on this Mac"
MAC_WELCOME_SIGN_IN = f"Sign in to connect it to your {NAME} account."
MAC_WELCOME_SIGNED_IN = f"This Mac is signed in to {NAME}."
MAC_CAN = f"While Otto is working for you, {NAME} can:"
MAC_SEES_AND_CONTROLS = "See your screen and control the mouse and keyboard"
MAC_WORKS_WITH_FILES = "Read and change files in the folders you choose"
MAC_RUNS_COMMANDS = "Run commands"
# Where the menu is, which the sentences below end with or go on from.
MAC_ICON = f"choose {NAME}'s icon in the menu bar"
MAC_WELCOME_AT_LOGIN = (
    f"{NAME} now starts when you log in to this Mac. To turn that off, {MAC_ICON}, then "
    "Start at login."
)
MAC_WELCOME_NOT_AT_LOGIN = (
    f"{NAME} could not be set to start when you log in to this Mac. To try again, "
    f"{MAC_ICON}, then Start at login."
)

# Why computer use and commands are off where a connection for this
# computer was set up in a terminal (`autogpt-shim install`, the setup
# card's command) and the program can't read what it was set up with: it
# may have been set up without one of them (app.Tray, which then holds
# both off). The start of a sentence that goes on with what is off.
# The menu's entry for a Mac's window for what macOS has to allow, while
# something is left (step.py has the window's words), and what the icon
# says where macOS took back something it had allowed.
MAC_STEP_ENTRY = "Let Otto use this Mac's screen…"
MAC_LOST = "macOS no longer allows something Otto needs."

SERVICE_NOT_READ = f"{NAME} couldn't read the settings it was set up with in a terminal"
SETTINGS_NOT_READ = f"{NAME} couldn't read its saved settings"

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


@dataclass(frozen=True)
class Allowed:
    """What a connected computer lets AutoGPT do besides work with files,
    for the first start's dialog: whether each of the two is on, and
    whether the menu can change it (not where the computer's own settings
    fix it)."""

    computer_use: bool = True
    commands: bool = True
    computer_use_in_menu: bool = True
    commands_in_menu: bool = True


def welcome(
    *,
    signed_in: bool,
    starts_at_login: bool,
    could_not: bool = False,
    allowed: Allowed = Allowed(),
    manner: Manner = Manner.WINDOWS,
    why_not_at_login: str | None = None,
    service_not_read: bool = False,
) -> Asked:
    """The first start's dialog: that the app is here, where its icon is
    and what it is called in the Start menu, what it lets AutoGPT do on
    this computer and where each is turned off, that it now starts at
    login (when that was turned on) and where to turn it off, and the
    sign-in, which the first button starts.

    What it lets AutoGPT do is on from the start (`allowed`), so a person
    is told at the start, in the words `autogpt-shim start` has for a
    terminal (what_is_on). The menu's entries are named only where
    choosing them changes something.

    `could_not` where the first start tried to turn start at login on and
    couldn't: the dialog says so in the same place, and where to try
    again. Left out, the dialog said nothing of starting at login, and a
    person took the app for one that does, as an app Setup installed is
    expected to. In this one dialog, and in no second one.

    On a Mac it says the same in a window of the app's own, with the
    Mac's words for where things are (_mac_welcome). That window also
    says two things this dialog leaves to the menu and to a later start:
    why start at login could not be set, where the OS's tray gave a reason
    of its own (`why_not_at_login`: what to do about it is to move the
    app, which the menu's entry can't do), and why the two switches are
    off where that is because a connection set up in a terminal could not
    be read (`service_not_read`)."""
    if manner is Manner.MAC:
        return _mac_welcome(
            signed_in, starts_at_login, could_not, allowed, why_not_at_login, service_not_read
        )
    said = [f"{WELCOME_ICON} {WELCOME_START_MENU}", _what_it_can_do(allowed)]
    if starts_at_login:
        said.append(WELCOME_AT_LOGIN)
    elif could_not:
        said.append(WELCOME_NOT_AT_LOGIN)
    said.append(WELCOME_SIGNED_IN if signed_in else WELCOME_SIGN_IN)
    buttons = (OK,) if signed_in else (SIGN_IN_NOW, NOT_NOW)
    return Asked(NAME, WELCOME_HEADING, "\n\n".join(said), buttons)


def _what_it_can_do(allowed: Allowed) -> str:
    """What AutoGPT can do on this computer, and the menu's entries that
    turn computer use and commands off or on."""
    said = what_is_on.can_do(computer_use=allowed.computer_use, commands=allowed.commands)
    computer_use = (what_is_on.COMPUTER_USE, COMPUTER_USE, allowed.computer_use)
    commands = (what_is_on.COMMANDS, COMMANDS, allowed.commands)
    switches = [
        switch
        for switch, in_menu in (
            (computer_use, allowed.computer_use_in_menu),
            (commands, allowed.commands_in_menu),
        )
        if in_menu
    ]
    if not switches:
        return said
    turn = what_is_on.to_turn(
        [name for name, _entry, _on in switches], [on for _name, _entry, on in switches]
    )
    entries = " or ".join(entry for _name, entry, _on in switches)
    return f"{said} {turn}, choose its icon, then {entries}."


def _mac_welcome(
    signed_in: bool,
    starts_at_login: bool,
    could_not: bool,
    allowed: Allowed,
    why_not_at_login: str | None,
    service_not_read: bool,
) -> Asked:
    """The first start's window on a Mac: that the app is on this Mac and
    the sign-in, under the heading; what it lets AutoGPT do, as a list of
    what is on; and under the list, in smaller letters, what is off, where
    each is turned off or on, and that the app now starts at login (or
    why it does not: the tray's own reason where it gave one, which says
    what to do, and otherwise that it could not be set and where to try
    again)."""
    does = [MAC_SEES_AND_CONTROLS] if allowed.computer_use else []
    does.append(MAC_WORKS_WITH_FILES)
    if allowed.commands:
        does.append(MAC_RUNS_COMMANDS)
    notes = _mac_switches(allowed, service_not_read)
    if starts_at_login:
        notes.append(MAC_WELCOME_AT_LOGIN)
    elif why_not_at_login:
        notes.append(why_not_at_login)
    elif could_not:
        notes.append(MAC_WELCOME_NOT_AT_LOGIN)
    lead = MAC_WELCOME_SIGNED_IN if signed_in else MAC_WELCOME_SIGN_IN
    window = Window(lead, MAC_CAN, tuple(does), tuple(notes))
    text = "\n\n".join([lead, "\n".join([MAC_CAN, *does]), *notes])
    buttons = (OK,) if signed_in else (SIGN_IN_NOW, NOT_NOW)
    return Asked(NAME, MAC_WELCOME_HEADING, text, buttons, window)


def _mac_switches(allowed: Allowed, service_not_read: bool = False) -> list[str]:
    """What the window says of the menu's two switches, as one note: which
    of them is off, and where each that the menu can change is turned off
    or on, by its entry's name. Nothing where both are on and the menu can
    change neither.

    With `service_not_read`, what is off is said with why: of the switches
    the menu can change, which are the ones held off for that."""
    turned_off = [
        name
        for name, on in (
            (what_is_on.COMPUTER_USE, allowed.computer_use),
            (what_is_on.COMMANDS, allowed.commands),
        )
        if not on
    ]
    held = [
        name
        for name, on, in_menu in (
            (what_is_on.COMPUTER_USE, allowed.computer_use, allowed.computer_use_in_menu),
            (what_is_on.COMMANDS, allowed.commands, allowed.commands_in_menu),
        )
        if not on and in_menu
    ]
    said = []
    if service_not_read and held:
        said.append(f"{SERVICE_NOT_READ}, so {what_is_on.off(held)}.")
        # What the Mac's own settings turn off is off for another reason.
        turned_off = [name for name in turned_off if name not in held]
    if turned_off:
        off = what_is_on.off(turned_off)
        said.append(f"{off[:1].upper()}{off[1:]}.")
    switches = [
        (entry, on)
        for entry, on, in_menu in (
            (COMPUTER_USE, allowed.computer_use, allowed.computer_use_in_menu),
            (COMMANDS, allowed.commands, allowed.commands_in_menu),
        )
        if in_menu
    ]
    if switches:
        turn = what_is_on.to_turn(
            [entry for entry, _on in switches], [on for _entry, on in switches]
        )
        said.append(f"{turn}, {MAC_ICON}.")
    return [" ".join(said)] if said else []


def settings_not_read(allowed: Allowed) -> str | None:
    """What the program says when it starts and can't read what it had
    kept of the menu's two switches (app._saved): that they are off, which
    is where it starts them then, and where to turn one on. Of the
    switches the menu can change, and nothing where it can change neither:
    those are as the computer's own settings have them."""
    return _so_they_are_off(SETTINGS_NOT_READ, allowed)


def service_not_read(allowed: Allowed) -> str | None:
    """What the program says when it has turned the menu's two switches
    off because a connection for this computer was set up in a terminal
    and it can't read what that was set up with (app.Tray): that they are
    off, why, and where to turn one on. Of the switches the menu can
    change, as above, and of those only what is off by now: a person may
    have turned one on again before this is said."""
    return _so_they_are_off(SERVICE_NOT_READ, allowed, off_by_now=True)


def _so_they_are_off(why: str, allowed: Allowed, *, off_by_now: bool = False) -> str | None:
    """`why`, that the switches the menu can change are off for it, and
    where to turn one on. None where the menu can change neither. With
    `off_by_now`, only of those `allowed` has as off, and None where it
    has none."""
    switches = [
        (name, entry)
        for name, entry, on, in_menu in (
            (
                what_is_on.COMPUTER_USE,
                COMPUTER_USE,
                allowed.computer_use,
                allowed.computer_use_in_menu,
            ),
            (what_is_on.COMMANDS, COMMANDS, allowed.commands, allowed.commands_in_menu),
        )
        if in_menu and not (off_by_now and on)
    ]
    if not switches:
        return None
    names = [name for name, _entry in switches]
    turn = what_is_on.to_turn(names, [False] * len(names))
    entries = " or ".join(entry for _name, entry in switches)
    return f"{why}, so {what_is_on.off(names)}. {turn}, choose its icon, then {entries}."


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
    state = facts.state
    return _switch(
        Entry(COMPUTER_USE, Action.COMPUTER_USE),
        facts,
        free,
        setting=facts.computer_use,
        fixed=facts.computer_use_fixed,
        runs_with=state.computer_use if state is not None else False,
    )


def _commands(facts: Facts, free: bool) -> Entry:
    state = facts.state
    return _switch(
        Entry(COMMANDS, Action.COMMANDS),
        facts,
        free,
        setting=facts.commands,
        fixed=facts.commands_fixed,
        runs_with=state.commands if state is not None else False,
    )


def _switch(
    entry: Entry, facts: Facts, free: bool, *, setting: bool, fixed: bool | None, runs_with: bool
) -> Entry:
    """A switch shows what a daemon runs with, and can be chosen only
    where choosing it changes that.

    `setting` is the program's own, which it starts its daemon with: off
    is held there, and the daemon is started without it whatever else
    says on. `fixed` is what else says of the switch, if anything does:
    the computer's own settings as the program read them, or a service
    that holds it off. `runs_with` is what the daemon that runs says of
    itself, which is what the tick shows while one runs: the settings can
    have changed since the program read them, and a daemon started since
    runs as they are now. Commands that run must never show as off.

    Fixed off, the entry can't be chosen: it is turned on where it was
    turned off. Fixed on, it can't be chosen either while it is on, since
    on is what the settings ask for. But where the program holds it off
    and the settings say on, off is what runs, and the entry is what turns
    it on: greyed there, an off that a person chose, or a service they set
    up, could not be undone anywhere."""
    state = facts.state
    running = state is not None and state.live
    if running and not facts.keeping:
        # A daemon something else started (at a terminal, say) has the
        # connection, with the setting it was started with: the program's
        # own setting is for the daemon it starts, and changes nothing here.
        return replace(entry, enabled=False, checked=runs_with)
    if fixed is False or (fixed is True and setting):
        return replace(entry, enabled=False, checked=runs_with if running else fixed)
    if running and runs_with != setting:
        # The program's own daemon runs with the other: as the computer's
        # own settings have it since the program read them, or for the
        # moment it takes to start the daemon again after a choice. The
        # entry shows what runs, and is not chosen meanwhile.
        return replace(entry, enabled=False, checked=runs_with)
    return replace(entry, enabled=free, checked=setting)


# The connection's words for a permission of macOS's that is missing.
MACOS_HAS_NOT_ALLOWED = frozenset(
    {"accessibility", "screen_recording", "accessibility+screen_recording"}
)


def _not_working(facts: Facts) -> tuple[Entry, ...]:
    """A line under the state for computer use that is on and can't work
    on this computer, in the daemon's words for why (and what to do): the
    computer is connected all the same, and the switch stays ticked, so
    nothing else would say it."""
    state = facts.state
    if state is None or not state.live or not state.computer_use:
        return ()
    # On a Mac the app looks for itself at what macOS allows, afresh: the
    # connection's word for a permission that is missing can be a moment
    # old, and names the switch as one version of macOS does. So in its
    # place the menu has the entry that opens the window, while something
    # is left, and nothing once nothing is.
    entry = (Entry(MAC_STEP_ENTRY, Action.STEP),) if facts.step_left else ()
    problem = state.computer_use_problem
    if problem is None or (facts.step_left is not None and problem in MACOS_HAS_NOT_ALLOWED):
        return entry
    why = local_state.NO_COMPUTER_USE.get(problem, local_state.NO_COMPUTER_USE["not_starting"])
    return (Entry(why, enabled=False), *entry)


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
    "COMMANDS",
    "COMPUTER_USE",
    "HELD_SECONDS",
    "LISTED_AS",
    "NAME",
    "Action",
    "Allowed",
    "Asked",
    "Doing",
    "Entry",
    "Facts",
    "Icon",
    "Manner",
    "View",
    "Window",
    "by_itself",
    "idle",
    "said",
    "other_connection",
    "service_not_read",
    "settings_not_read",
    "view",
    "welcome",
]
