"""The Mac's menu bar: an icon there, its menu, and the app's windows,
drawn from model.View with AppKit.

The icon is an `NSStatusItem` whose menu macOS opens, at a click and for
VoiceOver alike. What the program says and asks is an `NSAlert`. The first
start's window is a window of the app's own (model.Window): a logo, a
heading, a list and two buttons, made of AppKit's own controls, so that
VoiceOver reads it as it reads any window.

The window for what macOS has to allow is the same window going on
(`MacShell.walk`, which walk.py tells what to hold): its rows, each with a
button or a mark, and once nothing is left a small picture of the screen.
The picture is drawn from the bytes it is handed and written nowhere.

AppKit is the main thread's. `run` holds that thread for as long as the
app runs, and everything that draws is done there: a question asked from
another thread (a sign-in that failed, the first start's window) is handed
over, and its thread waits for the answer.

AppKit comes with pyobjc, which the standalone build and the package's
computer-use extra bring. This module imports without it, and nothing of
AppKit is loaded before a `MacShell` draws: what decides anything is
outside the calls and tested on every OS (`menu_rows`, `spoken`,
`login_agent`, `starts`, `why_not_at_login_from`, `window_parts`,
`step_parts`).

What starts the app at login is a LaunchAgent of the account's own
(`login_agent`): a file, which says what it starts and with which options,
and which macOS reads at the next login. It asks nothing of the app's
signature, where the app's own login item (`SMAppService`) is kept by
macOS under the identity the app is signed with, and takes no options.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import plistlib
import subprocess
import textwrap
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, assert_never
from xml.parsers.expat import ExpatError

from .. import install, packaged
from . import model, step
from .app import CantStartAtLogin
from .model import NAME, Action, Asked, Icon, Manner, View
from .step import Need
from .walk import Shown

logger = logging.getLogger(__name__)

ICONS = Path(__file__).parent / "icons"
# What macOS knows the app by: the bundle identifier in the app's
# Info.plist, which the build is given from the same place.
BUNDLE_ID = packaged.MAC_BUNDLE_ID
# The LaunchAgent that starts the app at login, by the app's own name: not
# the one `autogpt-shim install` writes for the command-line program
# (install.LAUNCHD_LABEL), which the app takes the place of.
LOGIN_LABEL = BUNDLE_ID
# Where macOS runs an app from that it has not been told to trust yet (one
# opened from the folder a browser downloaded it to): a copy at a path that
# is another one at every start, which no entry can name.
MOVED_ASIDE = "/AppTranslocation/"
# Said where Start at login is chosen there, and in the first start's
# window. It ends with opening the app from where it was moved to, and not
# with choosing Start at login again: opened from an Applications folder,
# the app's first start turns it on, and choosing it then would turn it
# off.
CANT_FROM_HERE = (
    f"{NAME} can't start at login from where it is now. Move {NAME} to the Applications "
    "folder and open it from there."
)
# How long a process the app owned has to stop, once it was asked to
# because the app is gone, before it is ended: what launchd gives a service
# after its own signal.
STOP_GRACE_SECONDS = 20
# The icon's size in the menu bar, in points, and how long a line of the
# menu that is only text may be before it is broken: a menu is as wide as
# its longest line, and a sentence makes one that crosses the screen.
ICON_POINTS = 18.0
TEXT_CHARACTERS = 46
# The first start's window: its width, the room around what it holds, and
# the logo's size, in points.
WINDOW_WIDTH = 440.0
WINDOW_MARGIN = 32.0
LOGO_POINTS = 64.0
# The window for what macOS has to allow: its width, the room around what
# it holds, the room a row keeps for its button or its mark, and how wide
# the picture of the screen is drawn, in points.
STEP_WIDTH = 480.0
STEP_MARGIN = 28.0
STEP_SIDE = 116.0
# How large a row's picture is drawn, in points.
STEP_SYMBOL_POINTS = 17.0
# How far from the screen's left edge the window stands once it stands
# aside, in points.
ASIDE_POINTS = 16.0
PICTURE_POINTS = 132.0
# The mark on the icon for something to look at, by macOS's name for it,
# and its size in the icon's corner.
ATTENTION_SYMBOL = "exclamationmark.triangle.fill"
ATTENTION_POINTS = 11.0
YES, NO, OK = "Yes", "No", "OK"
# The picture before each line of the window's list, by the name macOS has
# for it among its own symbols: the ones the page that approves the sign-in
# has beside the same lines. A line with none, or a Mac without the symbol,
# gets a plain mark.
SYMBOLS = {
    model.MAC_SEES_AND_CONTROLS: "desktopcomputer",
    model.MAC_WORKS_WITH_FILES: "folder",
    model.MAC_RUNS_COMMANDS: "terminal",
}

# What a watcher of the app's runs (own), given a process and a number of
# seconds. It waits for the end of what it reads, which comes when the app
# is gone, however it went. Then it asks the process to stop, as that
# process's service manager would, and ends it if it is still there after
# the seconds: one that takes no notice of being asked would stay
# connected with no icon, which is what the watcher is there to prevent.
#
# It signals a process by its number, and a number is given out again once
# its process is gone. So it notes when the process it was given began, as
# it starts, and signals only a process of that number that began then:
# the app takes the watcher away once its process has ended (leave_running),
# and an app that died between those two would have left a watcher to
# signal whatever has the number next. Where `ps` says nothing even of the
# watcher itself, when a process began can't be told, and the watcher goes
# by the number alone: one that stopped nothing there would leave a
# connection with no icon.
_END_WITH_THE_APP = """
began=$(/bin/ps -o lstart= -p "$1" 2>/dev/null)
can_tell=$(/bin/ps -o lstart= -p "$$" 2>/dev/null)
is_it() {
    [ -z "$can_tell" ] || [ "$(/bin/ps -o lstart= -p "$1" 2>/dev/null)" = "$began" ]
}
read -r _
is_it "$1" || exit 0
kill -TERM "$1" 2>/dev/null || exit 0
left="$2"
while kill -0 "$1" 2>/dev/null && is_it "$1"; do
    if [ "$left" -le 0 ]; then
        kill -KILL "$1" 2>/dev/null
        exit 0
    fi
    left=$((left - 1))
    /bin/sleep 1
done
"""


# The picture before each row of the window for what macOS has to allow,
# as above.
STEP_SYMBOLS = {
    Need.CONTROL: "hand.point.up.left",
    Need.SEE: "desktopcomputer",
    Need.FOLDERS: "folder",
    Need.SCRIPTS: "applescript",
}

# ── What decides, with no AppKit ─────────────────────────────────────────────


@dataclass(frozen=True)
class Row:
    """One row of the menu, as AppKit is given it. With no title it is a
    separator. `place` is the entry's place in `view.menu`, from 1, and 0
    for a row that can't be chosen."""

    title: str = ""
    place: int = 0
    enabled: bool = False
    ticked: bool = False
    key: str = ""


def menu_rows(view: View) -> list[Row]:
    """The menu's rows. A row that is only text is broken into lines where
    it is long (TEXT_CHARACTERS), and Quit takes the key a Mac's Quit has."""
    rows = []
    for place, entry in enumerate(view.menu, start=1):
        if not entry.label:
            rows.append(Row())
            continue
        if entry.action is None:
            title = "\n".join(textwrap.wrap(entry.label, TEXT_CHARACTERS)) or entry.label
            rows.append(Row(title))
            continue
        rows.append(
            Row(
                entry.label,
                place if entry.enabled else 0,
                entry.enabled,
                bool(entry.checked),
                "q" if entry.action is Action.QUIT else "",
            )
        )
    return rows


def spoken(view: View) -> str:
    """What VoiceOver says of the icon: the app's name and its state, which
    the picture alone says to nobody who can't see it, and what a mark on
    the icon is for."""
    parts = [part for part in view.tooltip.splitlines() if part]
    return " ".join([": ".join(parts[:2]), *parts[2:]])


# The kinds of thing the first start's window holds: each is drawn in its
# own way (MacShell._window, which has a branch for every one).
PartKind = Literal["heading", "text", "lead", "intro", "does", "note"]


def window_parts(asked: Asked) -> list[tuple[PartKind, str]]:
    """What the first start's window holds under its logo, from the top,
    each with its kind: how it is drawn, and so what the window says in
    which order."""
    parts: list[tuple[PartKind, str]] = [("heading", asked.heading)]
    window = asked.window
    if window is None:
        return [*parts, ("text", asked.text)]
    parts.append(("lead", window.lead))
    if window.does:
        parts.append(("intro", window.intro))
        parts += [("does", line) for line in window.does]
    parts += [("note", note) for note in window.notes]
    return parts


# The kinds of thing the window for what macOS has to allow holds.
StepKind = Literal[
    "heading", "text", "proof", "proof-note", "row", "line", "mark", "row-button", "button"
]


def step_parts(held: step.Step) -> list[tuple[StepKind, str]]:
    """What the window for what macOS has to allow holds, from the top,
    each with its kind: what VoiceOver reads, in this order. A row is its
    name, the line under it where it has one, and its mark or its button."""
    parts: list[tuple[StepKind, str]] = [("heading", held.heading)]
    if held.text:
        parts.append(("text", held.text))
    if held.proof:
        parts += [("proof", step.PROOF_TITLE), ("proof-note", step.PROOF_NOTE)]
    for row in held.rows:
        parts.append(("row", row.name))
        if row.line:
            parts.append(("line", row.line))
        parts.append(("mark", row.done) if row.done else ("row-button", row.button))
    parts += [("button", title) for title in held.buttons]
    return parts


def row_button_said(row: step.Row) -> str:
    """What VoiceOver says of a row's button: what it does and for which
    row, since two rows can have the same button."""
    return f"{row.button}: {row.name}"


def login_agent_file(home: Path | None = None) -> Path:
    """The account's file that starts the app at login."""
    return (home or Path.home()) / "Library" / "LaunchAgents" / f"{LOGIN_LABEL}.plist"


def login_agent(command: Sequence[str]) -> dict[str, Any]:
    """What starts the app at login, as launchd reads it: `command`, once,
    when the account logs in at this Mac's screen.

    Not kept running: the app is a person's to quit, and one that launchd
    started again would not stay quit. `AssociatedBundleIdentifiers` is
    what System Settings lists the entry under, among what starts at
    login: the app, where it knows it."""
    return {
        "Label": LOGIN_LABEL,
        "ProgramArguments": list(command),
        "RunAtLoad": True,
        "ProcessType": "Interactive",
        "LimitLoadToSessionType": "Aqua",
        "AssociatedBundleIdentifiers": [BUNDLE_ID],
    }


def starts(held: object, command: Sequence[str]) -> bool:
    """Whether `held`, what the account's file holds, starts `command` at
    login: this copy of the app, with these options. An entry for another
    copy, or another platform, is not this one's, and one a person turned
    off in the file starts nothing."""
    if not isinstance(held, dict):
        return False
    return held.get("ProgramArguments") == list(command) and held.get("Disabled") is not True


def forget_login_entry(program: str, home: Path | None = None) -> bool:
    """Take away the account's entry that starts the app at login, if the
    program it starts is `program`, whatever options it gives it. Whether
    it did. For the app's removal, where the app's own options are not
    known. An entry that starts another copy of the app (one unpacked
    elsewhere) is that copy's, and stays."""
    file = login_agent_file(home)
    try:
        held = plistlib.loads(file.read_bytes())
    except (OSError, ValueError, ExpatError):
        return False
    command = held.get("ProgramArguments") if isinstance(held, dict) else None
    if not isinstance(command, list) or command[:1] != [program]:
        return False
    try:
        file.unlink()
    except OSError:
        return False
    return True


# How `ps` is asked for every process and the file its program is: a
# number, then the file's whole path, one process a line.
_EVERY_PROGRAM = ("/bin/ps", "-axo", "pid=,comm=")


def programs_running_from(
    folder: str, *, but: int, listed: Callable[[], str] | None = None
) -> list[str]:
    """Each program that is running from `folder` or below it, but for
    process `but`, as `<file> (process <pid>)`. For the app before an
    update: the updater puts another app where this one is, and a program
    that still ran from it would run on from files that are gone.

    Where the processes can't be listed that is an error, and never
    "none".

    A program is the app's where its file, as `ps` writes it, is under the
    folder as it was given or as it resolves. Any other is resolved, and
    held to the folder again, only where its path holds the folder's own
    name (`AutoGPT.app`): a home reached by another way, through a link.
    This is asked several times a second while the app waits to be alone,
    of every process there is, and the rest could be the app's only by a
    link that someone made to the inside of the app or to the app under
    another name."""
    listing = (listed or _every_program)()
    given = folder.rstrip("/") + "/"
    under = os.path.realpath(folder).rstrip("/") + "/"
    named = "/" + os.path.basename(under.rstrip("/")) + "/"
    found = []
    for line in listing.splitlines():
        number, _blank, program = line.strip().partition(" ")
        if not number.isdigit() or int(number) == but:
            continue
        program = program.strip()
        the_apps = program.startswith((given, under)) or (
            named in program and os.path.realpath(program).startswith(under)
        )
        if the_apps:
            found.append(f"{program} (process {number})")
    return found


def _every_program() -> str:
    listed = subprocess.run(
        list(_EVERY_PROGRAM),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if listed.returncode != 0:
        raise OSError(f"ps ended with {listed.returncode}: {listed.stderr.strip()[:200]}")
    return listed.stdout


def why_not_at_login_from(program: str) -> str | None:
    """Why the app, run from the file `program`, could not be set to start
    at login, in words for a person; None when it could."""
    return CANT_FROM_HERE if MOVED_ASIDE in program else None


def in_applications(program: str, home: Path | None = None) -> bool:
    """Whether the file `program` is the program of an app that is kept
    where a Mac keeps its apps: in `/Applications`, or in the account's
    own `Applications` folder, at any depth. Not a copy in the folder it
    was unpacked or downloaded to, a volume it was only opened from, or a
    run from source, which is no app at all."""
    app = packaged.mac_app_of(program)
    if app is None:
        return False
    kept = (Path("/Applications"), (home or Path.home()) / "Applications")
    return any(Path(app).is_relative_to(folder) for folder in kept)


def has_appkit() -> bool:
    """Whether AppKit can be loaded here: what the menu bar is drawn with."""
    try:
        _appkit()
    except ImportError as exc:
        logger.warning("AppKit can't be loaded, so there is no menu bar icon: %s", exc)
        return False
    return True


# ── AppKit ───────────────────────────────────────────────────────────────────


@functools.cache
def _appkit() -> Any:
    import AppKit  # type: ignore[import-not-found]

    return AppKit


@functools.cache
def _target_class() -> Any:
    """The object AppKit sends its messages to: the timer's, a menu
    entry's, the menu's own and a window's. Made once: a class has one
    name in the Objective-C runtime for as long as the process runs."""
    import objc  # type: ignore[import-not-found]
    from Foundation import NSObject  # type: ignore[import-not-found]

    class AutoGPTMenuBarTarget(NSObject):  # type: ignore[misc]
        def initWithShell_(self, shell: Any) -> Any:  # noqa: N802
            self = objc.super(AutoGPTMenuBarTarget, self).init()
            if self is None:
                return None
            self._shell = shell
            return self

        def tick_(self, _timer: Any) -> None:
            self._shell._safely(self._shell._on_tick)

        def chosen_(self, sender: Any) -> None:
            self._shell._safely(lambda: self._shell._on_chosen(sender))

        def menuNeedsUpdate_(self, _menu: Any) -> None:  # noqa: N802
            # As the menu is about to open: its rows are the newest view's.
            self._shell._safely(self._shell._fill)

        def menuWillOpen_(self, _menu: Any) -> None:  # noqa: N802
            self._shell._menu_open = True

        def menuDidClose_(self, _menu: Any) -> None:  # noqa: N802
            self._shell._menu_open = False

        def pressed_(self, sender: Any) -> None:
            self._shell._safely(lambda: self._shell._on_pressed(sender))

        def windowWillClose_(self, notification: Any) -> None:  # noqa: N802
            self._shell._safely(lambda: self._shell._on_closed(notification.object()))

    return AutoGPTMenuBarTarget


class _Question:
    """A window that is up, and the answer its thread waits for."""

    def __init__(self, asked: Asked) -> None:
        self.asked = asked
        self.window: Any = None
        # The window's buttons, as AppKit holds them.
        self.buttons: list[Any] = []
        self.answer: str | None = None
        self.answered = threading.Event()


class MacShell:
    """app.Shell for macOS. `run` is called on the main thread, and every
    call into AppKit is made there."""

    manner = Manner.MAC
    stop_grace_seconds = STOP_GRACE_SECONDS

    def __init__(self, arguments: Sequence[str] = (), *, home: Path | None = None) -> None:
        self._arguments = list(arguments)
        self._home = home
        self._item: Any = None
        self._menu: Any = None
        self._target: Any = None
        self._images: dict[tuple[Icon, bool], Any] = {}
        self._view: View | None = None
        # The view the menu's rows were last made from.
        self._menu_view: View | None = None
        self._menu_open = False
        self._tick: Callable[[], None] = lambda: None
        self._chosen: Callable[[Action], None] = lambda _action: None
        self._ended = False
        self._set_up = False
        # Whether the app has finished launching: its loop has it do so,
        # and so does what it says before its loop runs (_launch).
        self._launched = False
        self._questions: list[_Question] = []
        # The window for what macOS has to allow, while it is up, and what
        # is called for a button of it (walk).
        self._walk_window: Any = None
        self._walk_pressed: Callable[[str], None] = lambda _name: None
        # Whether that window was moved to the screen's edge since it came
        # up: once, and a person who moves it back has it stay.
        self._walk_aside = False
        # Each process the app owns: its watcher, and the end of the pipe
        # the watcher reads, which the app holds open (own).
        self._watchers: dict[int, tuple[Any, int]] = {}
        self._watching = threading.Lock()
        # What the account's login entry was like when it was last read
        # (its file's time, size and number; None for no file), and
        # whether it starts this app (start_at_login).
        self._login_entry: tuple[tuple[int, int, int] | None, bool] | None = None

    # ── The icon and the menu ────────────────────────────────────────────

    def show(self, view: View) -> bool:
        self._view = view
        item = self._item
        if item is None:
            return False
        button = item.button()
        image = self._image(view.icon, view.attention)
        if image is not None:
            button.setImage_(image)
            button.setTitle_("")
        else:
            # Never an icon with nothing to see or to press.
            button.setTitle_(NAME)
        button.setToolTip_(view.tooltip)
        button.setAccessibilityLabel_(spoken(view))
        self._fill()
        return bool(item.isVisible())

    def _image(self, icon: Icon, attention: bool = False) -> Any:
        """The icon's picture at the menu bar's size, from the file that
        holds it at 16 to 48 pixels: AppKit takes the one that fits the
        screen it draws on. With `attention`, a warning mark in its lower
        right corner."""
        if (icon, attention) not in self._images:
            appkit = _appkit()
            file = str(ICONS / f"{icon.value}.ico")
            image = appkit.NSImage.alloc().initWithContentsOfFile_(file)
            if image is None:
                logger.warning("The icon %s could not be loaded", file)
            else:
                image.setSize_((ICON_POINTS, ICON_POINTS))
                image.setTemplate_(False)
                if attention:
                    image = self._marked(image)
            self._images[(icon, attention)] = image
        return self._images[(icon, attention)]

    def _marked(self, image: Any) -> Any:
        """`image` with the warning mark: macOS's own warning sign, yellow
        with a dark mark in it, or a plain dot on a Mac without it. Drawn
        when it is shown, at the sharpness of the screen it is shown on."""
        appkit = _appkit()
        side = ATTENTION_POINTS
        corner = ((ICON_POINTS - side, 0.0), (side, side))
        sign = appkit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(
            ATTENTION_SYMBOL, None
        )
        if sign is not None:
            colours = appkit.NSImageSymbolConfiguration.configurationWithPaletteColors_(
                [appkit.NSColor.blackColor(), appkit.NSColor.systemYellowColor()]
            )
            sign = sign.imageWithSymbolConfiguration_(colours) or sign

        def draw(_rect: Any) -> bool:
            whole = ((0.0, 0.0), (ICON_POINTS, ICON_POINTS))
            image.drawInRect_(whole)
            if sign is not None:
                sign.drawInRect_(corner)
            else:
                appkit.NSColor.systemOrangeColor().setFill()
                appkit.NSBezierPath.bezierPathWithOvalInRect_(corner).fill()
            return True

        marked = appkit.NSImage.imageWithSize_flipped_drawingHandler_(
            (ICON_POINTS, ICON_POINTS), False, draw
        )
        marked.setTemplate_(False)
        return marked

    def _fill(self) -> None:
        """Make the menu's rows from the view, unless they are that view's
        already. Never while the menu is open: its rows would change under
        the pointer, and the one a person was about to choose would be
        another. Called at each tick and as the menu is about to open, so
        that a menu that opens always holds the newest view's rows."""
        view, menu = self._view, self._menu
        if view is None or menu is None or self._menu_open or view == self._menu_view:
            return
        appkit = _appkit()
        menu.removeAllItems()
        for row in menu_rows(view):
            if not row.title:
                menu.addItem_(appkit.NSMenuItem.separatorItem())
                continue
            item = appkit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                row.title, "chosen:" if row.place else None, row.key
            )
            if row.place:
                item.setTarget_(self._target)
                # What the row does goes with the row: it is what it said
                # it was when it is chosen, however the state has moved
                # and whatever the menu holds by then.
                item.setRepresentedObject_(str(view.menu[row.place - 1].action))
            item.setTag_(row.place)
            item.setEnabled_(row.enabled)
            item.setState_(
                appkit.NSControlStateValueOn if row.ticked else appkit.NSControlStateValueOff
            )
            if "\n" in row.title:
                item.setAttributedTitle_(self._lines(row.title))
            menu.addItem_(item)
        self._menu_view = view

    def _lines(self, text: str) -> Any:
        """Text of more than one line for a menu's row, in the menu's own
        letters and in a colour that follows a light and a dark menu."""
        appkit = _appkit()
        return appkit.NSAttributedString.alloc().initWithString_attributes_(
            text,
            {
                appkit.NSFontAttributeName: appkit.NSFont.menuFontOfSize_(0),
                appkit.NSForegroundColorAttributeName: appkit.NSColor.secondaryLabelColor(),
            },
        )

    def _on_tick(self) -> None:
        self._tick()
        # A view that came while the menu was open is drawn once it closed.
        self._fill()

    def _on_chosen(self, row: Any) -> None:
        try:
            action = Action(str(row.representedObject()))
        except ValueError:
            # A row that does nothing.
            return
        self._chosen(action)

    # ── The app and its loop ─────────────────────────────────────────────

    def _app(self) -> Any:
        """The app, as one with no icon in the Dock and no menu bar of its
        own, which can still show a window and be typed into. Said here as
        well as in the app's Info.plist: a run from source has none."""
        appkit = _appkit()
        app = appkit.NSApplication.sharedApplication()
        if not self._set_up:
            app.setActivationPolicy_(appkit.NSApplicationActivationPolicyAccessory)
            self._set_up = True
        return app

    def run(self, tick: Callable[[], None], chosen: Callable[[Action], None]) -> None:
        appkit = _appkit()
        app = self._app()
        self._tick, self._chosen = tick, chosen
        self._target = _target_class().alloc().initWithShell_(self)
        bar = appkit.NSStatusBar.systemStatusBar()
        self._item = bar.statusItemWithLength_(appkit.NSVariableStatusItemLength)
        self._menu = appkit.NSMenu.alloc().initWithTitle_(NAME)
        # Each row is as the view says, and not as AppKit would work out
        # from whether its target answers.
        self._menu.setAutoenablesItems_(False)
        self._menu.setDelegate_(self._target)
        self._item.setMenu_(self._menu)
        button = self._item.button()
        button.setTitle_(NAME)
        button.setAccessibilityLabel_(NAME)
        timer = appkit.NSTimer.timerWithTimeInterval_target_selector_userInfo_repeats_(
            1.0, self._target, "tick:", None, True
        )
        # In every mode of the loop: the app goes on reading what the
        # connection says, and takes a `--quit`, while its menu is open or
        # an alert is up.
        appkit.NSRunLoop.currentRunLoop().addTimer_forMode_(timer, appkit.NSRunLoopCommonModes)
        self._safely(self._on_tick)
        try:
            if not self._ended:
                # The loop has the app finish launching before anything else.
                self._launched = True
                app.run()
        finally:
            timer.invalidate()
            bar.removeStatusItem_(self._item)
            self._item = self._menu = None

    def quit(self) -> None:
        """From any thread: the app's loop ends on its own thread, which
        takes the icon away and ends `run`."""
        self._ended = True
        for question in list(self._questions):
            question.answered.set()
        if self._target is not None:
            self._call_on_main(self._stop)

    def _stop(self) -> None:
        appkit = _appkit()
        app = self._app()
        for question in list(self._questions):
            if question.window is not None:
                question.window.close()
        walked, self._walk_window = self._walk_window, None
        if walked is not None:
            walked.close()
        if app.modalWindow() is not None:
            # An alert is up, in a loop of its own inside the app's: that
            # one ends first, and its caller ends the app's (_alert).
            app.stopModalWithCode_(appkit.NSModalResponseAbort)
        else:
            app.stop_(None)
        # Either loop looks at whether to end only once something arrives.
        nothing = appkit.NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(  # noqa: E501
            appkit.NSEventTypeApplicationDefined, (0.0, 0.0), 0, 0.0, 0, None, 0, 0, 0
        )
        app.postEvent_atStart_(nothing, True)

    def _safely(self, work: Callable[[], None]) -> None:
        """An error must not leave a call AppKit made: it has nowhere to
        go there but into the app's end."""
        try:
            work()
        except Exception:
            logger.exception("The menu bar could not do what was asked")

    def _call_on_main(self, work: Callable[[], None]) -> None:
        """Have `work` done on the main thread, at the loop's next turn,
        whichever thread asks and whatever the loop is in the middle of."""
        from PyObjCTools import AppHelper  # type: ignore[import-not-found]

        AppHelper.callAfter(lambda: self._safely(work))

    def _on_main(self, work: Callable[[], Any], otherwise: Any = None) -> Any:
        """Do `work` on the main thread and give what it answers, to the
        thread that asks, which waits for it: `otherwise` where the app
        quit first, or the work failed."""
        if _appkit().NSThread.isMainThread():
            return work()
        done = threading.Event()
        answers: list[Any] = []

        def run() -> None:
            try:
                answers.append(work())
            finally:
                done.set()

        self._call_on_main(run)
        while not done.wait(0.2):
            if self._ended:
                return otherwise
        return answers[0] if answers else otherwise

    # ── Dialogs ──────────────────────────────────────────────────────────

    def confirm(self, title: str, text: str) -> bool:
        # No is the button a stray Return presses: the question comes to
        # the front of whatever the person was typing in.
        return bool(self._on_main(lambda: self._alert(title, text, (NO, YES)), None) == YES)

    def tell(self, title: str, text: str) -> None:
        self._on_main(lambda: self._alert(title, text, (OK,)), None)

    def _alert(self, title: str, text: str, buttons: Sequence[str]) -> str | None:
        """Show an alert of macOS's own, in front of other windows, and
        wait for its button: the one chosen, or None for an alert that the
        app's end took away."""
        appkit = _appkit()
        app = self._app()
        if self._ended:
            return None
        self._launch(app)
        alert = appkit.NSAlert.alloc().init()
        alert.setMessageText_(title)
        alert.setInformativeText_(text)
        for button in buttons:
            alert.addButtonWithTitle_(button)
        # The app has no window that a person brought to the front: an
        # alert of its own, behind a browser's window, would be read by
        # nobody.
        alert.window().setLevel_(appkit.NSFloatingWindowLevel)
        app.activateIgnoringOtherApps_(True)
        chosen = self._modal(alert) - int(appkit.NSAlertFirstButtonReturn)
        if self._ended:
            # The app's own loop is still to end: this alert's was in the way.
            self._call_on_main(self._stop)
        return buttons[chosen] if 0 <= chosen < len(buttons) else None

    def _launch(self, app: Any) -> None:
        """Have the app finish launching before it shows a window, where
        its loop has not run yet: the loop does so before anything else,
        and an alert or a window may be asked for before the loop (a
        setting that keeps the app from starting is said so). Until the
        app has finished launching, what it shows is on the screen and is
        no window of the app's to accessibility, so VoiceOver has nothing
        of it. Once, and never for an app whose loop runs."""
        if not self._launched and not app.isRunning():
            app.finishLaunching()
        self._launched = True

    @staticmethod
    def _modal(alert: Any) -> int:
        """Show the alert and wait for its button: what AppKit answers."""
        return int(alert.runModal())

    def ask(self, asked: Asked) -> str | None:
        """Show `asked` and wait for its answer: the button chosen, or
        None for a window closed without one.

        A question that comes in parts (the first start's) is a window of
        the app's own, which the menu can be used beside: its thread waits,
        and the app's loop goes on. Any other is an alert."""
        if asked.window is None:
            text = f"{asked.heading}\n\n{asked.text}" if asked.heading else asked.text
            return self._on_main(lambda: self._alert(asked.title, text, asked.buttons), None)
        question = _Question(asked)
        if _appkit().NSThread.isMainThread():
            # Nothing else can wait on this thread: the window has it.
            if self._open(question):
                self._app().runModalForWindow_(question.window)
            if self._ended:
                # The app's own loop is still to end: this window's was in
                # the way.
                self._call_on_main(self._stop)
            return question.answer
        if not self._on_main(lambda: self._open(question), False):
            return None
        question.answered.wait()
        return question.answer

    def _open(self, question: _Question) -> bool:
        if self._ended:
            return False
        appkit = _appkit()
        app = self._app()
        self._launch(app)
        question.window, question.buttons = self._window(question.asked)
        self._questions.append(question)
        question.window.center()
        question.window.setLevel_(appkit.NSFloatingWindowLevel)
        question.window.makeKeyAndOrderFront_(None)
        app.activateIgnoringOtherApps_(True)
        return True

    def _on_pressed(self, button: Any) -> None:
        if self._walk_window is not None and button.window() == self._walk_window:
            self._walk_pressed(str(button.identifier() or ""))
            return
        for question in list(self._questions):
            if question.window is not None and button.window() == question.window:
                buttons = question.asked.buttons
                place = int(button.tag())
                question.answer = buttons[place] if 0 <= place < len(buttons) else None
                goes_on = question.answer in question.asked.goes_on
                if goes_on and self._app().modalWindow() != question.window:
                    self._keep_up(question)
                else:
                    question.window.close()

    def _keep_up(self, question: _Question) -> None:
        """The question is answered and its window stays, for what follows
        in its place (walk): its buttons can't be pressed again, and the
        thread that asked goes on."""
        self._questions.remove(question)
        self._walk_window = question.window
        for held in question.buttons:
            held.setEnabled_(False)
        question.answered.set()

    def _on_closed(self, window: Any) -> None:
        """A window of the app's has closed, by a button of its own or by
        the one in its corner: its question is answered, with what was
        chosen or with nothing."""
        if self._walk_window is not None and window == self._walk_window:
            # By the button in its corner: taken away from here, it is no
            # longer the window by the time it closes (_draw_walk).
            self._walk_window = None
            self._walk_aside = False
            self._walk_pressed("")
            return
        for question in list(self._questions):
            if question.window == window:
                self._questions.remove(question)
                question.answered.set()
                app = self._app()
                if app.modalWindow() == window:
                    app.stopModal()

    def _window(self, asked: Asked) -> tuple[Any, list[Any]]:
        """The first start's window, and its buttons."""
        window = self._a_window(asked.title)
        stack, buttons = self._first_stack(asked)
        self._hold(window, stack)
        return window, buttons

    def _a_window(self, title: str) -> Any:
        """A window of the app's own, with nothing in it yet."""
        appkit = _appkit()
        style = appkit.NSWindowStyleMaskTitled | appkit.NSWindowStyleMaskClosable
        window = appkit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            ((0.0, 0.0), (WINDOW_WIDTH, 300.0)), style, appkit.NSBackingStoreBuffered, False
        )
        window.setTitle_(title)
        # Kept by what waits for it, and not by AppKit alone.
        window.setReleasedWhenClosed_(False)
        window.setDelegate_(self._target)
        return window

    def _hold(self, window: Any, stack: Any) -> None:
        """Have `window` hold `stack`, in place of what it held, and be as
        tall and as wide as that. A window that is on the screen keeps its
        top edge and its middle where they are: it does not jump as what
        it holds changes."""
        content = window.contentView()
        for held in list(content.subviews()):
            held.removeFromSuperview()
        content.addSubview_(stack)
        for edge in ("topAnchor", "bottomAnchor", "leadingAnchor", "trailingAnchor"):
            ours, theirs = getattr(stack, edge)(), getattr(content, edge)()
            ours.constraintEqualToAnchor_(theirs).setActive_(True)
        size = stack.fittingSize()
        if not window.isVisible():
            window.setContentSize_(size)
            return
        was = window.frame()
        now = window.frameRectForContentRect_(((0.0, 0.0), (size.width, size.height)))
        left = was.origin.x + (was.size.width - now.size.width) / 2
        bottom = was.origin.y + was.size.height - now.size.height
        window.setFrame_display_(((left, bottom), (now.size.width, now.size.height)), True)

    def _first_stack(self, asked: Asked) -> tuple[Any, list[Any]]:
        """What the first start's window holds: the app's logo, the
        heading, and what model.Window holds, one under the other, then
        the buttons. Made of AppKit's own labels and buttons, which
        VoiceOver reads in this order."""
        appkit = _appkit()
        inner = WINDOW_WIDTH - 2 * WINDOW_MARGIN
        stack = appkit.NSStackView.alloc().initWithFrame_(((0.0, 0.0), (WINDOW_WIDTH, 300.0)))
        stack.setOrientation_(appkit.NSUserInterfaceLayoutOrientationVertical)
        stack.setAlignment_(appkit.NSLayoutAttributeCenterX)
        stack.setDistribution_(appkit.NSStackViewDistributionFill)
        stack.setSpacing_(10.0)
        stack.setEdgeInsets_((26.0, WINDOW_MARGIN, 26.0, WINDOW_MARGIN))
        stack.setTranslatesAutoresizingMaskIntoConstraints_(False)

        logo = appkit.NSImageView.imageViewWithImage_(self._app().applicationIconImage())
        logo.setImageScaling_(appkit.NSImageScaleProportionallyUpOrDown)
        self._said_as(logo, NAME)
        self._sized(logo, LOGO_POINTS, LOGO_POINTS)
        stack.addArrangedSubview_(logo)

        secondary = appkit.NSColor.secondaryLabelColor()
        last: Any = logo
        before: PartKind | Literal["logo"] = "logo"
        for kind, text in window_parts(asked):
            if kind == "heading":
                part = self._label(text, inner, size=22.0, bold=True, centred=True)
            elif kind == "lead":
                part = self._label(text, inner, colour=secondary, centred=True)
            elif kind == "intro":
                part = self._label(text, inner, medium=True)
            elif kind == "does":
                part = self._listed(text, inner)
            elif kind == "note":
                part = self._label(text, inner, size=11.0, colour=secondary)
            elif kind == "text":
                part = self._label(text, inner)
            else:
                assert_never(kind)
            # More room where one kind of thing ends and the next begins.
            if before in ("lead", "does") and kind != before:
                stack.setCustomSpacing_afterView_(20.0, last)
            stack.addArrangedSubview_(part)
            last, before = part, kind
        stack.setCustomSpacing_afterView_(22.0, last)
        buttons = []
        for place, title in enumerate(asked.buttons):
            button = appkit.NSButton.buttonWithTitle_target_action_(title, self._target, "pressed:")
            button.setTag_(place)
            # By its title too, for the window that goes on (walk).
            button.setIdentifier_(title)
            button.setControlSize_(appkit.NSControlSizeLarge)
            # Return presses the first, and Escape the last of several.
            # Not now is never what Return presses, also where it is the
            # only button (while the Mac signs in).
            if title == model.NOT_NOW or (place and place == len(asked.buttons) - 1):
                button.setKeyEquivalent_("\x1b")
            elif place == 0:
                button.setKeyEquivalent_("\r")
            button.setTranslatesAutoresizingMaskIntoConstraints_(False)
            button.widthAnchor().constraintEqualToConstant_(inner).setActive_(True)
            stack.addArrangedSubview_(button)
            buttons.append(button)
        return stack, buttons

    # ── The window for what macOS has to allow ───────────────────────────

    def walk(self, shown: Shown | None, pressed: Callable[[str], None]) -> None:
        """app.Walks: show `shown` in the window, in place of what it
        held, opening it where it is not up, or take the window away."""
        self._walk_pressed = pressed
        if _appkit().NSThread.isMainThread():
            self._draw_walk(shown)
        else:
            self._call_on_main(lambda: self._draw_walk(shown))

    def _draw_walk(self, shown: Shown | None) -> None:
        appkit = _appkit()
        window = self._walk_window
        if shown is None:
            # No longer the window before it closes: closed from here, it
            # is not a person who closed it (_on_closed).
            self._walk_window = None
            self._walk_aside = False
            if window is not None:
                window.close()
            return
        if self._ended:
            return
        if shown.step is not None:
            stack = self._step_stack(shown.step, shown.picture)
        elif shown.asked is not None:
            stack, _buttons = self._first_stack(shown.asked)
        else:
            return
        if window is not None:
            self._hold(window, stack)
            if shown.aside and not self._walk_aside:
                self._walk_aside = True
                self._stand_aside(window)
            return
        app = self._app()
        self._launch(app)
        window = self._walk_window = self._a_window(NAME)
        self._walk_aside = False
        self._hold(window, stack)
        window.center()
        # In front of other apps' windows, System Settings among them: the
        # app has no icon in the Dock to find a window behind them by.
        window.setLevel_(appkit.NSFloatingWindowLevel)
        window.makeKeyAndOrderFront_(None)
        app.activateIgnoringOtherApps_(True)

    @staticmethod
    def _stand_aside(window: Any) -> None:
        """Move the window to the left edge of its screen, at the height
        it is at. System Settings and macOS's own questions come up in the
        middle of the screen, and the window stays in front of other apps'
        windows: left where it was, it would lie over the switch a person
        was sent to. At the left it lies over the list of pages at most."""
        screen = window.screen() or _appkit().NSScreen.mainScreen()
        if screen is None:
            return
        left = screen.visibleFrame().origin.x + ASIDE_POINTS
        frame = window.frame()
        if frame.origin.x <= left:
            return
        moved = ((left, frame.origin.y), (frame.size.width, frame.size.height))
        window.setFrame_display_animate_(moved, True, True)

    def _step_stack(self, held: step.Step, picture: bytes | None) -> Any:
        """What the window for what macOS has to allow holds: its heading,
        the paragraph under it, the picture of the screen once nothing is
        left, a row for each thing, and the buttons, in the order
        `step_parts` has them."""
        appkit = _appkit()
        inner = STEP_WIDTH - 2 * STEP_MARGIN
        stack = appkit.NSStackView.alloc().initWithFrame_(((0.0, 0.0), (STEP_WIDTH, 300.0)))
        stack.setOrientation_(appkit.NSUserInterfaceLayoutOrientationVertical)
        stack.setAlignment_(appkit.NSLayoutAttributeLeading)
        stack.setDistribution_(appkit.NSStackViewDistributionFill)
        stack.setSpacing_(16.0)
        stack.setEdgeInsets_((24.0, STEP_MARGIN, 22.0, STEP_MARGIN))
        stack.setTranslatesAutoresizingMaskIntoConstraints_(False)
        secondary = appkit.NSColor.secondaryLabelColor()

        heading = self._label(held.heading, inner, size=20.0, bold=True)
        stack.addArrangedSubview_(heading)
        if held.text:
            stack.setCustomSpacing_afterView_(6.0, heading)
            stack.addArrangedSubview_(self._label(held.text, inner, colour=secondary))
        if held.proof:
            stack.addArrangedSubview_(self._proof(picture, inner))
        for row in held.rows:
            stack.addArrangedSubview_(self._step_row(row, inner))

        buttons = appkit.NSStackView.alloc().initWithFrame_(((0.0, 0.0), (inner, 32.0)))
        buttons.setOrientation_(appkit.NSUserInterfaceLayoutOrientationHorizontal)
        buttons.setSpacing_(8.0)
        self._sized(buttons, inner, None)
        for title in held.buttons:
            button = appkit.NSButton.buttonWithTitle_target_action_(title, self._target, "pressed:")
            button.setIdentifier_(title)
            button.setControlSize_(appkit.NSControlSizeLarge)
            if title == step.DONE:
                button.setEnabled_(held.done_enabled)
                # Return presses it once it can be pressed.
                if held.done_enabled:
                    button.setKeyEquivalent_("\r")
                button.setTranslatesAutoresizingMaskIntoConstraints_(False)
                button.widthAnchor().constraintGreaterThanOrEqualToConstant_(104.0).setActive_(True)
            else:
                button.setKeyEquivalent_("\x1b")
            # At the window's right edge, as a Mac's own windows have them.
            buttons.addView_inGravity_(button, appkit.NSStackViewGravityTrailing)
        stack.addArrangedSubview_(buttons)
        return stack

    def _step_row(self, row: step.Row, width: float) -> Any:
        """One row: its picture, its name with the line under it, and at
        the right its button, or the mark of a row that is done."""
        appkit = _appkit()
        picture_width, gap = 24.0, 12.0
        symbol = appkit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(
            STEP_SYMBOLS[row.need], None
        )
        if symbol is not None:
            larger = appkit.NSImageSymbolConfiguration.configurationWithPointSize_weight_(
                STEP_SYMBOL_POINTS, appkit.NSFontWeightRegular
            )
            symbol = symbol.imageWithSymbolConfiguration_(larger) or symbol
            picture = appkit.NSImageView.imageViewWithImage_(symbol)
            picture.setContentTintColor_(appkit.NSColor.labelColor())
            self._sized(picture, picture_width, picture_width)
        else:
            picture = appkit.NSTextField.labelWithString_("\u2022")
            picture.setAlignment_(appkit.NSTextAlignmentCenter)
            picture.setTextColor_(appkit.NSColor.secondaryLabelColor())
            self._sized(picture, picture_width, None)
        self._said_as(picture, None)

        text_width = width - picture_width - STEP_SIDE - 2 * gap
        said = [self._label(row.name, text_width, medium=True)]
        if row.line:
            said.append(
                self._label(
                    row.line, text_width, size=11.0, colour=appkit.NSColor.secondaryLabelColor()
                )
            )
        text = appkit.NSStackView.stackViewWithViews_(said)
        text.setOrientation_(appkit.NSUserInterfaceLayoutOrientationVertical)
        text.setAlignment_(appkit.NSLayoutAttributeLeading)
        text.setSpacing_(3.0)

        if row.done:
            side = self._mark(row.done)
        else:
            side = appkit.NSButton.buttonWithTitle_target_action_(
                row.button, self._target, "pressed:"
            )
            side.setIdentifier_(row.need.value)
            side.setAccessibilityLabel_(row_button_said(row))
        holder = appkit.NSStackView.alloc().initWithFrame_(((0.0, 0.0), (STEP_SIDE, 24.0)))
        holder.setOrientation_(appkit.NSUserInterfaceLayoutOrientationHorizontal)
        holder.addView_inGravity_(side, appkit.NSStackViewGravityTrailing)
        self._sized(holder, STEP_SIDE, None)

        line = appkit.NSStackView.stackViewWithViews_([picture, text, holder])
        line.setOrientation_(appkit.NSUserInterfaceLayoutOrientationHorizontal)
        line.setAlignment_(appkit.NSLayoutAttributeCenterY)
        line.setSpacing_(gap)
        return line

    def _mark(self, said: str) -> Any:
        """The mark of a row that is done: a tick and its word, in green.
        The tick says nothing the word doesn't."""
        appkit = _appkit()
        green = appkit.NSColor.systemGreenColor()
        word = appkit.NSTextField.labelWithString_(said)
        word.setFont_(appkit.NSFont.systemFontOfSize_weight_(13.0, appkit.NSFontWeightMedium))
        word.setTextColor_(green)
        tick = appkit.NSImage.imageWithSystemSymbolName_accessibilityDescription_("checkmark", None)
        if tick is None:
            return word
        picture = appkit.NSImageView.imageViewWithImage_(tick)
        picture.setContentTintColor_(green)
        self._sized(picture, 15.0, 15.0)
        self._said_as(picture, None)
        mark = appkit.NSStackView.stackViewWithViews_([picture, word])
        mark.setOrientation_(appkit.NSUserInterfaceLayoutOrientationHorizontal)
        mark.setAlignment_(appkit.NSLayoutAttributeCenterY)
        mark.setSpacing_(5.0)
        return mark

    def _proof(self, picture: bytes | None, width: float) -> Any:
        """The picture of the screen, small, with its two lines beside it.
        Made from the bytes in hand: nothing of it is written anywhere."""
        appkit = _appkit()
        gap = 14.0
        shown: Any = None
        if picture:
            from Foundation import NSData  # type: ignore[import-not-found]

            image = appkit.NSImage.alloc().initWithData_(
                NSData.dataWithBytes_length_(picture, len(picture))
            )
            if image is not None and image.size().width > 0:
                high = PICTURE_POINTS * image.size().height / image.size().width
                shown = appkit.NSImageView.imageViewWithImage_(image)
                shown.setImageScaling_(appkit.NSImageScaleProportionallyUpOrDown)
                self._sized(shown, PICTURE_POINTS, max(40.0, min(high, 110.0)))
                shown.setWantsLayer_(True)
                shown.layer().setCornerRadius_(6.0)
                shown.layer().setMasksToBounds_(True)
                shown.layer().setBorderWidth_(1.0)
                shown.layer().setBorderColor_(appkit.NSColor.separatorColor().CGColor())
                # The line beside it says what it is.
                self._said_as(shown, None)
        text_width = width - (PICTURE_POINTS + gap if shown is not None else 0.0)
        said = appkit.NSStackView.stackViewWithViews_(
            [
                self._label(step.PROOF_TITLE, text_width, medium=True),
                self._label(
                    step.PROOF_NOTE,
                    text_width,
                    size=11.0,
                    colour=appkit.NSColor.secondaryLabelColor(),
                ),
            ]
        )
        said.setOrientation_(appkit.NSUserInterfaceLayoutOrientationVertical)
        said.setAlignment_(appkit.NSLayoutAttributeLeading)
        said.setSpacing_(3.0)
        proof = appkit.NSStackView.stackViewWithViews_(
            [shown, said] if shown is not None else [said]
        )
        proof.setOrientation_(appkit.NSUserInterfaceLayoutOrientationHorizontal)
        proof.setAlignment_(appkit.NSLayoutAttributeCenterY)
        proof.setSpacing_(gap)
        return proof

    def _label(
        self,
        text: str,
        width: float,
        *,
        size: float = 13.0,
        bold: bool = False,
        medium: bool = False,
        colour: Any = None,
        centred: bool = False,
    ) -> Any:
        """A line or a paragraph of text, `width` wide, which wraps."""
        appkit = _appkit()
        label = appkit.NSTextField.wrappingLabelWithString_(text)
        label.setSelectable_(False)
        weight = (
            appkit.NSFontWeightBold
            if bold
            else appkit.NSFontWeightMedium
            if medium
            else appkit.NSFontWeightRegular
        )
        label.setFont_(appkit.NSFont.systemFontOfSize_weight_(size, weight))
        if colour is not None:
            label.setTextColor_(colour)
        label.setAlignment_(
            appkit.NSTextAlignmentCenter if centred else appkit.NSTextAlignmentNatural
        )
        label.setPreferredMaxLayoutWidth_(width)
        label.setTranslatesAutoresizingMaskIntoConstraints_(False)
        label.widthAnchor().constraintEqualToConstant_(width).setActive_(True)
        return label

    def _listed(self, text: str, width: float) -> Any:
        """One line of the list: its picture, or a plain mark, and the
        text. The picture says nothing the text doesn't, and VoiceOver
        passes it by."""
        appkit = _appkit()
        mark_width = 20.0
        symbol = None
        if text in SYMBOLS:
            symbol = appkit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(
                SYMBOLS[text], None
            )
        if symbol is not None:
            mark = appkit.NSImageView.imageViewWithImage_(symbol)
            mark.setContentTintColor_(appkit.NSColor.labelColor())
            self._sized(mark, mark_width, mark_width)
        else:
            mark = appkit.NSTextField.labelWithString_("\u2022")
            mark.setAlignment_(appkit.NSTextAlignmentCenter)
            mark.setTextColor_(appkit.NSColor.secondaryLabelColor())
            self._sized(mark, mark_width, None)
        self._said_as(mark, None)
        row = appkit.NSStackView.stackViewWithViews_(
            [mark, self._label(text, width - mark_width - 10.0)]
        )
        row.setOrientation_(appkit.NSUserInterfaceLayoutOrientationHorizontal)
        row.setAlignment_(appkit.NSLayoutAttributeCenterY)
        row.setSpacing_(10.0)
        return row

    @staticmethod
    def _said_as(view: Any, said: str | None) -> None:
        """What VoiceOver says of a picture or a mark: `said`, or nothing
        at all, where it is passed by.

        Of a control, the cell that draws it is what VoiceOver reads, so
        the name is the cell's and only the cell's: a view that is named
        as well is a second thing in the window, of no kind. A picture
        that is passed by is taken from both."""
        cell = view.cell()
        if said is None:
            view.setAccessibilityElement_(False)
        if cell is not None:
            cell.setAccessibilityElement_(said is not None)
            if said is not None:
                cell.setAccessibilityLabel_(said)

    @staticmethod
    def _sized(view: Any, width: float, height: float | None) -> None:
        view.setTranslatesAutoresizingMaskIntoConstraints_(False)
        view.widthAnchor().constraintEqualToConstant_(width).setActive_(True)
        if height is not None:
            view.heightAnchor().constraintEqualToConstant_(height).setActive_(True)

    # ── Folders, the daemon's process, start at login ────────────────────

    def open_folder(self, folder: Path) -> None:
        """Open `folder` in the Finder."""
        appkit = _appkit()
        address = appkit.NSURL.fileURLWithPath_isDirectory_(str(folder), True)
        self._on_main(lambda: appkit.NSWorkspace.sharedWorkspace().openURL_(address), None)

    def own(self, pid: int) -> None:
        """Have process `pid` asked to stop when the app ends, however it
        ends: quit, crashed, or ended from Activity Monitor.

        macOS ends nothing with the app that started it: a daemon left
        behind would keep this Mac connected with no icon to say so. A
        small watcher reads from a pipe whose other end only the app
        holds. The app's end closes that end, whatever ended the app, and
        the watcher then asks the process to stop, as its service
        manager's signal would: the daemon stops in order, and ends what
        it had under way. One that has not stopped `stop_grace_seconds`
        later is ended."""
        read, write = os.pipe()
        try:
            watcher = subprocess.Popen(
                ["/bin/sh", "-c", _END_WITH_THE_APP, "sh", str(pid), str(self.stop_grace_seconds)],
                stdin=read,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                # Not ended with the app by a signal sent to all of what
                # the app started: it has its work to do just then.
                start_new_session=True,
            )
        except OSError:
            os.close(write)
            raise
        finally:
            os.close(read)
        with self._watching:
            self._watchers[pid] = (watcher, write)

    def leave_running(self, pid: int) -> None:
        """Process `pid` has ended: nothing is left to ask, and what it
        left running runs on. Its watcher goes first, so that it asks
        nothing of whatever process has that number next."""
        with self._watching:
            watcher, write = self._watchers.pop(pid, (None, None))
        if watcher is None or write is None:
            return
        with contextlib.suppress(OSError):
            watcher.kill()
        with contextlib.suppress(OSError):
            os.close(write)
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            watcher.wait(5)

    def _command(self) -> list[str]:
        """What a login starts: this copy of the app, with the options
        that say which platform it is for."""
        return [*packaged.tray_command(), *self._arguments]

    def start_at_login(self) -> bool | None:
        """Whether the account's login starts this copy of the app, with
        these options.

        Asked at every tick, on the thread that draws. The entry's file is
        read and taken apart only when it is another file than the last
        time, or has changed: otherwise the answer is the one from then."""
        file = login_agent_file(self._home)
        try:
            found = file.stat()
        except OSError:
            like = None
        else:
            like = (found.st_mtime_ns, found.st_size, found.st_ino)
        kept = self._login_entry
        if kept is not None and kept[0] == like:
            return kept[1]
        starts_it = False
        if like is not None:
            try:
                held = plistlib.loads(file.read_bytes())
            except (OSError, ValueError, ExpatError):
                # A file that is no entry: nothing starts.
                held = None
            starts_it = starts(held, self._command())
        self._login_entry = (like, starts_it)
        return starts_it

    def why_not_at_login(self) -> str | None:
        return why_not_at_login_from(self._command()[0])

    def at_login_by_itself(self) -> bool:
        """Only where the app is kept as an app is: an entry written with
        nobody asked would otherwise name the folder a copy was unpacked
        or downloaded to, and stay behind when that copy is thrown away."""
        return in_applications(self._command()[0], self._home)

    def set_start_at_login(self, on: bool) -> None:
        """Write the account's entry, or take it away. launchd is asked
        nothing: it reads the folder at the next login, and an entry it
        loaded at this one is the app that runs, which taking the entry
        out of launchd now would end."""
        file = login_agent_file(self._home)
        if not on:
            file.unlink(missing_ok=True)
            return
        cant = self.why_not_at_login()
        if cant is not None:
            # Written all the same, the entry would read as on here and
            # start nothing at the next login.
            raise CantStartAtLogin(cant)
        entry = plistlib.dumps(login_agent(self._command())).decode("utf-8")
        install.write_atomic(file, entry)


__all__ = [
    "BUNDLE_ID",
    "CANT_FROM_HERE",
    "ICONS",
    "LOGIN_LABEL",
    "MOVED_ASIDE",
    "MacShell",
    "PartKind",
    "Row",
    "STOP_GRACE_SECONDS",
    "SYMBOLS",
    "forget_login_entry",
    "has_appkit",
    "in_applications",
    "login_agent",
    "login_agent_file",
    "menu_rows",
    "programs_running_from",
    "spoken",
    "starts",
    "why_not_at_login_from",
    "window_parts",
]
